import asyncio
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from tempfile import SpooledTemporaryFile
from threading import Barrier, BoundedSemaphore, Event
from time import monotonic
from typing import BinaryIO
from unittest.mock import patch
from zlib import crc32

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, WebPImagePlugin

from krishimitra.app import create_app
from krishimitra.config import Settings
from krishimitra.inference import OnnxPredictor
from krishimitra.scans import (
    MAX_REQUEST_BYTES,
    MAX_UPLOAD_BYTES,
    Prediction,
    ScanResult,
    ScanWorker,
    process,
    validate_image,
)

SCAN_PATH = "/api/v1/scans"
SETTINGS = Settings(_env_file=None, environment="production")
INVALID_IMAGE = {"detail": "Choose a valid JPEG, PNG, or WebP image."}


def image_bytes(fmt: str, **options) -> bytes:
    data = BytesIO()
    with Image.new("RGB", (32, 32), "green") as image:
        image.save(data, format=fmt, **options)
    return data.getvalue()


def png_chunk(name: bytes, data: bytes) -> bytes:
    return len(data).to_bytes(4) + name + data + crc32(name + data).to_bytes(4)


@pytest.fixture
def png() -> bytes:
    data = BytesIO()
    # Exceed Starlette's default disk spill threshold with a generated fixture.
    with Image.new("RGB", (640, 640), "green") as image:
        image.save(data, format="PNG", compress_level=0)
    return data.getvalue()


@pytest.fixture
def local_worker(monkeypatch):
    # Spawning cannot carry parent-side mocks, file handles or call counters.
    def run(worker, upload, deadline):
        if upload is None:
            return worker.predictor.is_ready()
        image = upload.image
        return process(worker.predictor, image.file, image.content_type, upload.crop, upload.locale)

    monkeypatch.setattr(ScanWorker, "run", run)


class SyntheticPredictor:
    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.received = []

    def is_ready(self) -> bool:
        return self.ready

    def predict(self, image: BinaryIO, *, crop: str | None, locale: str | None) -> Prediction:
        assert image.tell() == 0 and image.read(8).startswith((b"\x89PNG", b"\xff\xd8", b"RIFF"))
        assert not image._rolled
        self.received.append((image, crop, locale))
        return Prediction(
            status="uncertain",
            crop=crop,
            disease=None,
            reason="Synthetic result",
            action="Use a clearer photo.",
            modelVersion="test-only",
        )


@pytest.mark.parametrize("finish_image", [False, True])
def test_incomplete_multipart_closes_upload(monkeypatch, finish_image):
    capacity = BoundedSemaphore(1)
    monkeypatch.setattr("krishimitra.scans._capacity", capacity)
    body = (
        b'--test\r\nContent-Disposition: form-data; name="image"; filename="private.png"\r\n'
        b"Content-Type: image/png\r\n\r\n" + image_bytes("PNG")
    )
    if finish_image:
        body += b'\r\n--test\r\nContent-Disposition: form-data; name="crop"\r\n\r\nprivate'
    predictor = SyntheticPredictor()
    with (
        SpooledTemporaryFile() as file,
        patch("starlette.formparsers.SpooledTemporaryFile", return_value=file) as opened,
        patch.object(ScanWorker, "run") as run,
        TestClient(create_app(SETTINGS, predictor=predictor)) as client,
    ):
        response = client.post(
            SCAN_PATH, content=body, headers={"Content-Type": "multipart/form-data; boundary=test"}
        )
        assert response.status_code == 400
        assert response.json() == {"detail": "Invalid multipart upload."}
        opened.assert_called_once()
        assert file.closed
        run.assert_not_called()
        assert capacity.acquire(blocking=False)


def test_liveness_and_unavailable_model(png: bytes, tmp_path) -> None:
    predictor = OnnxPredictor(tmp_path / "missing-manifest.json")
    with TestClient(create_app(SETTINGS, predictor=predictor)) as client:
        live = client.get("/healthz")
        assert live.status_code == 200
        assert live.json() == {"status": "ok"}
        ready = client.get("/readyz")
        scan = client.post(SCAN_PATH, files={"image": ("leaf.png", png, "image/png")})
        malformed = client.post(SCAN_PATH, files={"image": ("leaf.png", b"invalid", "image/png")})
        mismatched = client.post(SCAN_PATH, files={"image": ("leaf.png", png, "image/jpeg")})

    for response in (ready, scan, malformed, mismatched):
        assert response.status_code == 503
        assert response.json() == {"detail": "Scan model is unavailable."}


def test_injected_predictor(png: bytes, local_worker) -> None:
    predictor = SyntheticPredictor()
    with TestClient(create_app(SETTINGS, predictor=predictor)) as client:
        assert client.get("/readyz").status_code == 200
        results = []
        for save in ("false", "true"):
            response = client.post(
                SCAN_PATH,
                data={"crop": "rice", "locale": "en-IN", "save": save},
                files={"image": ("leaf.png", png, "image/png")},
            )
            assert response.status_code == 200
            result = ScanResult.model_validate(response.json())
            assert result.model_dump(exclude={"requestId"}) == {
                "status": "uncertain",
                "crop": "rice",
                "disease": None,
                "reason": "Synthetic result",
                "action": "Use a clearer photo.",
                "confidence": None,
                "modelVersion": "test-only",
                "saved": False,
            }
            results.append(result.requestId)

        predictor.ready = False
        assert client.get("/readyz").status_code == 503
        assert client.post(SCAN_PATH, files={"image": ("leaf.png", png)}).status_code == 503

    assert all(results) and results[0] != results[1]
    assert [(crop, locale) for _, crop, locale in predictor.received] == [("rice", "en-IN")] * 2
    assert all(image.closed for image, _, _ in predictor.received)


@pytest.mark.parametrize(
    ("file_data", "status"),
    [
        (None, 422),
        (b"", 422),
        (b"synthetic-private-input", 422),
        (b"\x89PNG\r\n\x1a\n", 422),
        (b"x" * MAX_REQUEST_BYTES, 413),
    ],
)
def test_rejects_invalid_uploads(file_data: bytes | None, status: int) -> None:
    files = (
        {"crop": (None, "rice")}
        if file_data is None
        else {"image": ("synthetic-private-filename.png", file_data, "image/png")}
    )
    with TestClient(create_app(SETTINGS, predictor=SyntheticPredictor())) as client:
        response = client.post(SCAN_PATH, files=files)

    assert response.status_code == status
    assert set(response.json()) == {"detail"}
    assert "synthetic-private" not in response.text


@pytest.mark.parametrize("kind", ["invalid-apng", "decompression-warning", "decompression-error"])
def test_pillow_warnings_are_private(kind, capsys, caplog, recwarn, local_worker) -> None:
    png = image_bytes("PNG")
    if kind == "invalid-apng":
        # Zero frames makes Pillow warn and fall back to a still PNG.
        data = png[:33] + png_chunk(b"acTL", bytes(8)) + png[33:]
    else:
        side = 5000 if kind == "decompression-warning" else 7000
        data = png[:8] + png_chunk(b"IHDR", side.to_bytes(4) * 2 + png[24:29]) + png[33:]
    predictor = SyntheticPredictor()
    with TestClient(create_app(SETTINGS, predictor=predictor)) as client:
        response = client.post(SCAN_PATH, files={"image": ("synthetic-private.png", data)})

    assert response.status_code == 422 and response.json() == INVALID_IMAGE
    assert not predictor.received
    assert not recwarn.list
    output = capsys.readouterr()
    assert output.out == output.err == ""
    assert not caplog.records


@pytest.mark.parametrize("kind", ["missing-idat", "truncated-webp", "webp-eof"])
def test_decoder_failure_closes_upload(kind, monkeypatch, local_worker) -> None:
    if kind == "missing-idat":
        png = image_bytes("PNG")
        data = png[:33] + png[-12:]  # IHDR and IEND, no image data for verify().
    else:
        data = image_bytes("WEBP")[:30]
        if kind == "webp-eof":
            # The native decoder can report truncation as OSError before frame decoding.
            data = image_bytes("WEBP")

            def fail_frame(self):
                raise EOFError("synthetic-private")

            monkeypatch.setattr(WebPImagePlugin.WebPImageFile, "_get_next", fail_frame)

    predictor = SyntheticPredictor()
    with (
        patch("krishimitra.scans.validate_image", wraps=validate_image) as validate,
        TestClient(create_app(SETTINGS, predictor=predictor)) as client,
    ):
        response = client.post(SCAN_PATH, files={"image": ("leaf", data)})
    assert response.status_code == 422 and response.json() == INVALID_IMAGE
    assert validate.call_args.args[0].closed
    assert not predictor.received


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_accepts_still_images(fmt: str, local_worker) -> None:
    predictor = SyntheticPredictor()
    with TestClient(create_app(SETTINGS, predictor=predictor)) as client:
        response = client.post(SCAN_PATH, files={"image": ("leaf", image_bytes(fmt))})
    assert response.status_code == 200
    assert len(predictor.received) == 1


@pytest.mark.parametrize("fmt", ["MPO", "PNG", "WEBP", "GIF"])
def test_rejects_multiframe_and_unsupported_images(fmt: str, local_worker) -> None:
    with Image.new("RGB", (32, 32), "red") as second:
        data = image_bytes(fmt, save_all=True, append_images=[second])
    predictor = SyntheticPredictor()
    with TestClient(create_app(SETTINGS, predictor=predictor)) as client:
        response = client.post(SCAN_PATH, files={"image": ("leaf.jpg", data, "image/jpeg")})
    assert response.status_code == 422 and response.json() == INVALID_IMAGE
    assert not predictor.received


@pytest.mark.parametrize(
    "chunk,payload",
    [
        (b"VP8 ", bytes(3) + b"\x9d\x01\x2a" + (5000).to_bytes(2, "little") * 2),
        (b"VP8L", b"\x2f" + (4999 | (4999 << 14)).to_bytes(4, "little")),
        (b"VP8X", bytes(4) + (4999).to_bytes(3, "little") * 2),
        (b"VP8X", b""),
    ],
)
def test_rejects_bad_webp_before_open(chunk: bytes, payload: bytes, local_worker) -> None:
    body = b"WEBP" + chunk + len(payload).to_bytes(4, "little") + payload
    data = b"RIFF" + len(body).to_bytes(4, "little") + body
    with (
        TestClient(create_app(SETTINGS, predictor=SyntheticPredictor())) as client,
        patch.object(Image, "open") as decoder,
    ):
        response = client.post(SCAN_PATH, files={"image": ("leaf.webp", data)})
    decoder.assert_not_called()
    assert response.status_code == 422 and response.json() == INVALID_IMAGE


@pytest.mark.parametrize("extra,status", [(-1, 200), (0, 200), (1, 413)])
def test_photo_size_excludes_multipart_metadata(extra: int, status: int, local_worker) -> None:
    png = image_bytes("PNG")
    padding = bytes(MAX_UPLOAD_BYTES + extra - len(png) - 12)
    data = png[:-12] + png_chunk(b"paDd", padding) + png[-12:]
    predictor = SyntheticPredictor()
    with TestClient(create_app(SETTINGS, predictor=predictor)) as client:
        response = client.post(
            SCAN_PATH,
            data={"crop": "rice", "locale": "en-IN", "save": "false"},
            files={"image": ("leaf.png", data)},
        )
    assert response.status_code == status
    assert len(predictor.received) == (status == 200)


@pytest.mark.parametrize("mime", ["image/jpeg", "text/plain"])
def test_mime_must_match_image(mime):
    with TestClient(create_app(SETTINGS, predictor=SyntheticPredictor())) as client:
        response = client.post(SCAN_PATH, files={"image": ("leaf", image_bytes("PNG"), mime)})
    assert response.status_code == 415


def test_pixel_limit_before_decode(local_worker):
    png = image_bytes("PNG")
    dimensions = (4001).to_bytes(4) + (4000).to_bytes(4)
    data = png[:8] + png_chunk(b"IHDR", dimensions + png[24:29]) + png[33:]
    with TestClient(create_app(SETTINGS)) as client, patch.object(Image.Image, "load") as load:
        response = client.post(SCAN_PATH, files={"image": ("leaf.png", data)})
    load.assert_not_called()
    assert response.status_code == 413


def test_queue_capacity(monkeypatch, local_worker):
    from krishimitra import scans

    predictor = SyntheticPredictor()
    started, full, finish = Event(), Event(), Event()
    submit = scans._worker.submit
    predict = predictor.predict
    submitted = []

    def track(*args):
        job = submit(*args)
        submitted.append(job)
        if len(submitted) == 3:
            full.set()
        return job

    def slow(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return predict(*args, **kwargs)

    monkeypatch.setattr(scans._worker, "submit", track)
    monkeypatch.setattr(predictor, "predict", slow)
    files = {"image": ("leaf.png", image_bytes("PNG"))}
    with (
        TestClient(create_app(SETTINGS, predictor=predictor)) as client,
        ThreadPoolExecutor(3) as pool,
    ):
        try:
            requests = [pool.submit(client.post, SCAN_PATH, files=files) for _ in range(3)]
            assert started.wait(3) and full.wait(3)
            assert sum(job.running() for job in submitted) == 1
            response = client.post(SCAN_PATH, files=files)
            assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0
        finally:
            finish.set()
        assert all(request.result().status_code == 200 for request in requests)


def test_timeout_keeps_running_slot(monkeypatch, local_worker):
    from krishimitra import scans

    capacity = BoundedSemaphore(1)
    monkeypatch.setattr(scans, "_capacity", capacity)
    monkeypatch.setattr(scans, "SCAN_TIMEOUT", 0.25)
    predictor = SyntheticPredictor()
    finish = Event()
    files = {"image": ("leaf.png", image_bytes("PNG"))}
    with (
        TestClient(create_app(SETTINGS, predictor=predictor)) as client,
        patch.object(
            predictor, "predict", side_effect=lambda *args, **kwargs: finish.wait(3)
        ) as predict,
    ):
        try:
            response = client.post(SCAN_PATH, files=files)
            assert response.status_code == 429 and response.headers["Retry-After"]
            assert client.post(SCAN_PATH, files=files).status_code == 429
            predict.assert_called_once()
        finally:
            finish.set()
        assert capacity.acquire(timeout=3)
        assert predict.call_args.args[0].closed


def test_coalesces_queued_readiness_checks(monkeypatch, local_worker):
    from krishimitra import scans

    finish = Event()
    callers = Barrier(2)
    submitted = []
    submit = scans._worker.submit
    stalled = submit(finish.wait, 5)

    def track(fn, *args):
        job = submit(fn, *args)
        if args and args[0] is None:
            submitted.append(job)
            result = job.result

            def wait(timeout):
                callers.wait(3)
                return result(timeout)

            job.result = wait
        return job

    monkeypatch.setattr(scans._worker, "submit", track)
    files = {"image": ("leaf.png", image_bytes("PNG"))}
    with (
        TestClient(create_app(SETTINGS, predictor=SyntheticPredictor())) as client,
        ThreadPoolExecutor(2) as pool,
    ):
        try:
            with monkeypatch.context() as context:
                context.setattr(scans, "SCAN_TIMEOUT", 0.25)
                requests = [pool.submit(client.get, "/readyz") for _ in range(2)]
                assert all(request.result(timeout=4).status_code == 503 for request in requests)
                assert len(submitted) == 1 and submitted[0].cancelled()
        finally:
            finish.set()
        assert stalled.result(timeout=1)
        assert pool.submit(client.post, SCAN_PATH, files=files).result(timeout=2).status_code == 200


class StallingPredictor:
    def __init__(self):
        self.started = multiprocessing.get_context("spawn").Event()
        self.resume = multiprocessing.get_context("spawn").Event()

    def is_ready(self):
        return True

    def predict(self, image, *, crop, locale):
        if crop == "stall":
            self.started.set()
            self.resume.wait()
        return Prediction(
            status="uncertain",
            crop=crop,
            disease=None,
            reason="blur",
            action="retake_in_daylight",
            modelVersion=str(os.getpid()),
        )


def children():
    return {child.pid for child in multiprocessing.active_children()}


def test_stalled_process_is_reaped_and_replaced(monkeypatch):
    from krishimitra import scans

    original = children()
    predictor = StallingPredictor()
    capacity = BoundedSemaphore(1)
    monkeypatch.setattr(scans, "_capacity", capacity)
    files = {"image": ("leaf.png", image_bytes("PNG"))}
    with TestClient(create_app(SETTINGS, predictor=predictor)) as client:
        first = client.post(SCAN_PATH, files=files)
        assert first.status_code == 200
        pid = int(first.json()["modelVersion"])
        assert children() - original == {pid}
        with (
            monkeypatch.context() as context,
            SpooledTemporaryFile() as upload,
            patch("starlette.formparsers.SpooledTemporaryFile", return_value=upload),
            ThreadPoolExecutor(1) as pool,
        ):
            context.setattr(scans, "SCAN_TIMEOUT", 1)
            start = monotonic()
            stalled = pool.submit(client.post, SCAN_PATH, files=files, data={"crop": "stall"})
            assert predictor.started.wait(3)
            assert upload.closed
            assert not capacity.acquire(blocking=False)
            assert client.post(SCAN_PATH, files=files).status_code == 429
            response = stalled.result(timeout=3)
            assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0
            assert capacity.acquire(timeout=1)
            assert monotonic() - start < 4
            assert upload.closed and children() == original
            capacity.release()
        recovered = client.post(SCAN_PATH, files=files)
        assert recovered.status_code == 200
        replacement = int(recovered.json()["modelVersion"])
        assert replacement != pid and children() - original == {replacement}
    assert children() == original


@pytest.fixture
def lifecycle(monkeypatch):
    capacity = BoundedSemaphore(3)
    monkeypatch.setattr("krishimitra.scans._capacity", capacity)
    predictor = StallingPredictor()
    worker = ScanWorker(predictor)
    with patch("krishimitra.app.ScanWorker", return_value=worker):
        app = create_app(SETTINGS, predictor=predictor)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    try:
        yield app.router.lifespan_context(app), client, worker, capacity
    finally:
        # Reap the real child even if a lifecycle assertion fails.
        predictor.resume.set()
        asyncio.run(worker.shutdown())


def test_cancelled_shutdown_drains_scan(lifecycle):
    lifespan, client, worker, capacity = lifecycle
    predictor = worker.predictor
    original = children()

    async def run():
        async with client:
            await lifespan.__aenter__()
            files = {"image": ("leaf.png", image_bytes("PNG"))}
            request = asyncio.create_task(
                client.post(SCAN_PATH, files=files, data={"crop": "stall"})
            )
            assert await asyncio.to_thread(predictor.started.wait, 8)
            assert len(children() - original) == 1
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request

            closing = asyncio.create_task(lifespan.__aexit__(None, None, None))
            await asyncio.sleep(0)  # Queue close behind the running prediction.
            for _ in range(2):
                closing.cancel()
                await asyncio.sleep(0)
                assert not closing.done()
            assert (await client.get("/readyz")).status_code == 503
            assert (await client.post(SCAN_PATH, files=files)).status_code == 503
            predictor.resume.set()
            with pytest.raises(asyncio.CancelledError):
                await closing
            assert children() == original
            assert all(capacity.acquire(blocking=False) for _ in range(3))

    asyncio.run(run())


@pytest.mark.parametrize("path", [SCAN_PATH, "/readyz"])
def test_shutdown_prevents_child_start(lifecycle, path):
    lifespan, client, worker, capacity = lifecycle
    original = children()
    paused, resume = Event(), Event()
    ctx = multiprocessing.get_context("spawn")
    pipe = ctx.Pipe

    def paused_pipe():
        paused.set()
        assert resume.wait(5)
        return pipe()

    async def run():
        async with client:
            await lifespan.__aenter__()
            files = {"image": ("leaf.png", image_bytes("PNG"))}
            request = asyncio.create_task(
                client.get(path) if path == "/readyz" else client.post(path, files=files)
            )
            try:
                assert await asyncio.to_thread(paused.wait, 3)
                closing = asyncio.create_task(lifespan.__aexit__(None, None, None))
                assert await asyncio.to_thread(worker.stopping.wait, 3)
            finally:
                resume.set()
            await closing
            response = await request
            assert response.status_code == 503
            assert response.json() == {"detail": "Scan model is unavailable."}
            start.assert_not_called()
            assert worker.connection is None and children() == original
            assert all(capacity.acquire(blocking=False) for _ in range(3))

    with (
        patch.object(ctx, "Pipe", paused_pipe),
        patch.object(ctx.Process, "start", side_effect=RuntimeError) as start,
    ):
        asyncio.run(run())


@pytest.mark.parametrize(
    "tail",
    [None, b"\r\n--test--\r\n", b"", b"\r\n--test\r\nbad header\r\n"],
    ids=["paused", "complete", "incomplete", "malformed"],
)
def test_upload_finishing_after_shutdown_is_rejected(lifecycle, tail):
    lifespan, client, _, capacity = lifecycle
    original = children()
    paused, resume = asyncio.Event(), asyncio.Event()

    async def body():
        yield (
            b'--test\r\nContent-Disposition: form-data; name="image"; filename="private.png"\r\n'
            b"Content-Type: image/png\r\n\r\n" + image_bytes("PNG")
        )
        paused.set()
        try:
            await resume.wait()
        except asyncio.CancelledError:
            if tail is None:
                raise
            # Simulate a receive that delivers its last chunk despite cancellation.
        yield tail

    async def run():
        async with client:
            async with lifespan:
                assert (await client.get("/readyz")).status_code == 200
                assert len(children() - original) == 1
                headers = {"Content-Type": "multipart/form-data; boundary=test"}
                request = asyncio.create_task(
                    client.post(SCAN_PATH, content=body(), headers=headers)
                )
                await asyncio.wait_for(paused.wait(), 3)
                assert not upload.closed
            assert upload.closed and children() == original
            assert all(capacity.acquire(blocking=False) for _ in range(3))
            rejected = await asyncio.wait_for(request, 3)
            resume.set()
            for response in (rejected, await client.get("/readyz")):
                assert response.status_code == 503
                assert response.json() == {"detail": "Scan model is unavailable."}
            assert upload.closed and children() == original
            assert not capacity.acquire(blocking=False)

    with (
        SpooledTemporaryFile() as upload,
        patch("starlette.formparsers.SpooledTemporaryFile", return_value=upload),
    ):
        asyncio.run(run())


def test_prediction_failure_is_private(local_worker):
    predictor = SyntheticPredictor()
    with (
        TestClient(create_app(SETTINGS, predictor=predictor)) as client,
        patch.object(predictor, "predict", side_effect=RuntimeError("synthetic-private")),
    ):
        response = client.post(SCAN_PATH, files={"image": ("leaf.png", image_bytes("PNG"))})
    assert response.status_code == 503
    assert response.json() == {"detail": "Scan model is unavailable."}
