import asyncio
import logging
import multiprocessing
import warnings
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from multiprocessing.connection import Connection
from threading import BoundedSemaphore, Event, Lock, Timer
from time import monotonic
from typing import BinaryIO, Literal, Protocol, Self
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel, FiniteFloat, ValidationError, model_validator
from python_multipart.multipart import parse_options_header
from starlette.formparsers import MultiPartParser

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024  # Multipart headers and form fields.
MAX_IMAGE_PIXELS = 16_000_000
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
# Preserve the decoder's existing bomb rejection in addition to the upload limit.
Image.MAX_IMAGE_PIXELS = 24_000_000


class ScanUpload(BaseModel):
    image: UploadFile
    crop: str | None = None
    locale: str | None = None
    save: bool = False


class Prediction(BaseModel):
    status: Literal["healthy", "possible_disease", "uncertain"]
    crop: str | None
    disease: str | None
    reason: str
    action: str
    confidence: FiniteFloat | None = None
    modelVersion: str

    @model_validator(mode="after")
    def validate_disease(self) -> Self:
        if self.status != "possible_disease" and self.disease is not None:
            raise ValueError("Disease must be null for healthy or uncertain predictions")
        return self


class ScanResult(Prediction):
    saved: Literal[False]
    requestId: str


class ScanError(BaseModel):
    detail: str


class ScanPredictor(Protocol):
    def crops(self) -> list[str]: ...

    def is_ready(self) -> bool: ...

    def predict(self, image: BinaryIO, *, crop: str | None, locale: str | None) -> Prediction: ...


class MemoryMultipartParser(MultiPartParser):
    # The stream is capped at this size so uploads never roll over to disk.
    spool_max_size = MAX_REQUEST_BYTES
    complete = False

    def on_end(self) -> None:
        self.complete = True

    async def parse(self):
        form = await super().parse()
        if not self.complete:
            # An unfinished file may not yet be in FormData.
            for file in self._files_to_close_on_error:
                file.close()
            raise HTTPException(400, "Invalid multipart upload.")
        return form


async def bounded_body(request: Request) -> AsyncIterator[bytes]:
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Scan request is too large.")
        yield chunk


def check_webp_size(header: bytes) -> None:
    # Pillow allocates the WebP canvas during open, before we can inspect image.size.
    if header[:4] != b"RIFF" or header[8:12] != b"WEBP":
        return
    chunk = header[12:16]
    if chunk == b"VP8 " and len(header) >= 30 and header[23:26] == b"\x9d\x01\x2a":
        width = int.from_bytes(header[26:28], "little") & 0x3FFF
        height = int.from_bytes(header[28:30], "little") & 0x3FFF
    elif chunk == b"VP8L" and len(header) >= 25 and header[20] == 0x2F:
        bits = int.from_bytes(header[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
    elif chunk == b"VP8X" and len(header) >= 30:
        width = int.from_bytes(header[24:27], "little") + 1
        height = int.from_bytes(header[27:30], "little") + 1
    else:
        raise ValueError("Invalid WebP header")
    if not width or not height or width * height > Image.MAX_IMAGE_PIXELS:
        raise ValueError("Invalid WebP dimensions")
    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(413, "Photo exceeds 16 megapixels.")


def validate_image(file: BinaryIO, mime: str | None = None) -> None:
    try:
        if mime not in (None, "application/octet-stream", "image/jpeg", "image/png", "image/webp"):
            raise HTTPException(415, "Choose a JPEG, PNG, or WebP image.")
        check_webp_size(file.read(30))
        file.seek(0)
        with Image.open(file, formats=IMAGE_FORMATS) as image:
            if (
                image.format not in IMAGE_FORMATS
                or getattr(image, "is_animated", False)
                or getattr(image, "n_frames", 1) > 1
            ):
                raise ValueError("Unsupported image")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Photo exceeds 16 megapixels.")
            if mime not in (None, "application/octet-stream", Image.MIME[image.format]):
                raise HTTPException(415, "Photo format does not match its media type.")
            image.verify()
        file.seek(0)
        with Image.open(file, formats=IMAGE_FORMATS) as image:
            image.load()
        file.seek(0)
    except (
        OSError,
        SyntaxError,
        ValueError,
        IndexError,
        EOFError,
        Warning,
        Image.DecompressionBombError,
    ):
        raise HTTPException(422, "Choose a valid JPEG, PNG, or WebP image.") from None


_worker = ThreadPoolExecutor(max_workers=1)
_capacity = BoundedSemaphore(3)  # One running scan and two waiting uploads.
SCAN_TIMEOUT = 10
REAP_GRACE = 0.5


def busy() -> HTTPException:
    return HTTPException(429, "Scanner busy. Try again shortly.", headers={"Retry-After": "3"})


def process(
    predictor: ScanPredictor, file: BinaryIO, mime: str | None, crop: str | None, locale: str | None
) -> Prediction:
    from krishimitra.inference import OnnxPredictor

    onnx = isinstance(predictor, OnnxPredictor)
    try:
        validate_image(file, mime)
    except HTTPException as exc:
        if not onnx or exc.status_code == 413:
            raise
        invalid = (exc.status_code, exc.detail)
    except Exception:
        invalid = (422, "Choose a valid JPEG, PNG, or WebP image.")
    else:
        try:
            if onnx or predictor.is_ready():
                return predictor.predict(file, crop=crop, locale=locale)
        except Exception:
            pass
        raise HTTPException(503, "Scan model is unavailable.") from None
    # Decoder exceptions can still reference encoded data through their tracebacks.
    file.close()
    if not onnx or predictor.is_ready():
        raise HTTPException(*invalid)
    raise HTTPException(503, "Scan model is unavailable.")


def _configure_warnings():
    warnings.filterwarnings("error", module=r"^PIL(\.|$)")
    warnings.filterwarnings("error", category=Image.DecompressionBombWarning)


def _handle(predictor: ScanPredictor, connection: Connection):
    request = connection.recv()
    try:
        if request is None:
            return predictor.is_ready()
        # Wait for the sender to release its copy of the encoded upload.
        connection.recv_bytes()
        data, mime, crop, locale = request
        del request
        with BytesIO(data) as file:
            del data
            return process(predictor, file, mime, crop, locale)
    except HTTPException as exc:
        return exc.status_code, exc.detail
    except Exception:
        return 503, "Scan model is unavailable."


def _serve(connection: Connection, predictor: ScanPredictor):
    _configure_warnings()
    with connection:
        try:
            while True:
                # Drop request and result references before waiting for the next upload.
                connection.send(_handle(predictor, connection))
        except EOFError, OSError:
            return


class ScanWorker:
    """Serialize child creation, requests and reaping on a single supervisor thread."""

    def __init__(self, predictor: ScanPredictor):
        self.predictor = predictor
        self.child = None
        self.connection = None
        self.stopping = Event()
        self._lifecycle = Lock()
        self.parsing: set[asyncio.Task] = set()

    def check_running(self):
        if self.stopping.is_set():
            raise HTTPException(503, "Scan model is unavailable.")

    def _stop(self, *, blocking: bool):
        if not self._lifecycle.acquire(blocking=blocking):
            return
        try:
            self.stopping.set()
        finally:
            self._lifecycle.release()

    async def _drain(self):
        if not self.stopping.is_set():
            await asyncio.to_thread(self._stop, blocking=True)
        uploads = tuple(self.parsing)
        for task in uploads:
            task.cancel()
        await asyncio.gather(*uploads, return_exceptions=True)
        await asyncio.wrap_future(_worker.submit(self.close))

    async def shutdown(self):
        # Close admission before yielding unless a child is already starting.
        self._stop(blocking=False)
        cleanup = asyncio.create_task(self._drain())
        cancelled = None
        # Defer even repeated cancellation until the supervisor has reaped the child.
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as exc:
                cancelled = exc
        cleanup.result()
        if cancelled is not None:
            raise cancelled

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.child is not None:
            # EOF lets an idle worker exit normally. Never reuse its slot before exit.
            self.child.join(timeout=REAP_GRACE)
            if self.child.is_alive():
                self.child.kill()
                self.child.join()
            self.child.close()
            self.child = None

    def run(self, upload: ScanUpload | None, deadline: float):
        # An upload or queued job may have outlived the application.
        self.check_running()
        if monotonic() >= deadline:
            raise busy()
        try:
            if self.child is None:
                ctx = multiprocessing.get_context("spawn")
                with self._lifecycle:
                    self.check_running()
                # Shutdown can win while the pipe is being prepared.
                self.connection, other = ctx.Pipe()
                with other:
                    child = ctx.Process(target=_serve, args=(other, self.predictor), daemon=True)
                    with self._lifecycle:
                        self.check_running()
                        child.start()
                        self.child = child
            # Cover blocked pipe writes during spawn as well as decode and inference.
            watchdog = Timer(max(0, deadline - monotonic()), self.child.kill)
            watchdog.start()
            try:
                if upload is None:
                    self.connection.send(None)
                else:
                    image = upload.image
                    with image.file:
                        data = image.file.read()
                    self.connection.send((data, image.content_type, upload.crop, upload.locale))
                    del data
                    self.connection.send_bytes(b"")
                result = self.connection.recv()
            finally:
                watchdog.cancel()
                watchdog.join()
            if monotonic() >= deadline:
                raise TimeoutError
        except Exception:
            self.close()
            self.check_running()
            if monotonic() >= deadline:
                raise busy() from None
            raise HTTPException(503, "Scan model is unavailable.") from None
        if isinstance(result, tuple):
            raise HTTPException(*result)
        return result


def scan_routes(worker: ScanWorker) -> APIRouter:
    _configure_warnings()
    routes = APIRouter()
    readiness_lock = Lock()
    readiness_job = None

    @routes.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @routes.get("/readyz", responses={503: {"model": ScanError}})
    def readyz() -> dict[str, str]:
        nonlocal readiness_job
        worker.check_running()
        try:
            with readiness_lock:
                if readiness_job is None or readiness_job.done():
                    readiness_job = _worker.submit(worker.run, None, monotonic() + SCAN_TIMEOUT)
                job = readiness_job
            try:
                ready = job.result(SCAN_TIMEOUT)
            except TimeoutError:
                job.cancel()
                ready = False
        except Exception:
            ready = False
        if not ready:
            raise HTTPException(503, "Scan model is unavailable.")
        return {"status": "ready"}

    @routes.get("/api/v1/crops")
    def crops() -> list[str]:
        try:
            return worker.predictor.crops()
        except Exception:
            return []

    @routes.post(
        "/api/v1/scans",
        responses={code: {"model": ScanError} for code in (400, 413, 415, 422, 429, 503)},
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"multipart/form-data": {"schema": ScanUpload.model_json_schema()}},
            }
        },
    )
    async def scan(request: Request) -> ScanResult:
        worker.check_running()
        media_type, _ = parse_options_header(request.headers.get("content-type"))
        if media_type != b"multipart/form-data":
            raise HTTPException(415, "Submit a multipart image upload.")
        if not _capacity.acquire(blocking=False):
            raise busy()
        start = monotonic()
        parser = MemoryMultipartParser(
            request.headers, bounded_body(request), max_files=1, max_fields=3, max_part_size=1024
        )
        job = form = None

        try:
            parsing = asyncio.create_task(parser.parse())
            worker.parsing.add(parsing)
            try:
                form = await asyncio.wait_for(parsing, timeout=15)
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(400, "Invalid multipart upload.") from None
            finally:
                worker.parsing.remove(parsing)
                worker.check_running()
            try:
                upload = ScanUpload.model_validate(dict(form))
            except ValidationError:
                raise HTTPException(422, "Provide an image and valid scan options.") from None
            if upload.image.size is None or upload.image.size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Photo exceeds 8 MiB.")
            job = _worker.submit(worker.run, upload, monotonic() + SCAN_TIMEOUT)
            # Also close uploads whose jobs exit before sending them.
            job.add_done_callback(lambda _: upload.image.file.close())
            # Only the supervisor releases the slot, after a timed-out child has been reaped.
            job.add_done_callback(lambda _: _capacity.release())
            future = asyncio.wrap_future(job)
            future.add_done_callback(lambda done: done.exception())
            # Give the watchdog time to reap the child before an immediate retry.
            done, _ = await asyncio.wait([future], timeout=SCAN_TIMEOUT + REAP_GRACE)
            if not done:
                # Expired queued jobs fail before reading, even if native inference stalls.
                if not job.running():
                    upload.image.file.close()
                raise busy()
            prediction = future.result()
        finally:
            if job is None:
                _capacity.release()
                if form is not None:
                    await form.close()

        logging.getLogger("krishimitra").info(
            "status=%s duration_ms=%d model_version=%s",
            prediction.status,
            (monotonic() - start) * 1000,
            prediction.modelVersion,
        )
        return ScanResult(**prediction.model_dump(), saved=False, requestId=uuid4().hex)

    return routes
