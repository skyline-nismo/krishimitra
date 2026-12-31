from contextlib import asynccontextmanager
from logging import Logger
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.routing import request_response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from krishimitra import __version__
from krishimitra.config import Settings, get_settings
from krishimitra.inference import OnnxPredictor
from krishimitra.logging import configure_logging
from krishimitra.scans import ScanPredictor, ScanWorker, scan_routes

__all__ = ["HealthResponse", "app", "create_app"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    environment: str


def _redact_lifespan(app: ASGIApp, logger: Logger) -> ASGIApp:
    async def dispatch(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "lifespan":
            return await app(scope, receive, send)

        async def safe_send(message: Message) -> None:
            if message["type"] in ("lifespan.startup.failed", "lifespan.shutdown.failed"):
                # Starlette sends a formatted traceback while the exception is still active.
                logger.exception("ASGI %s", message["type"])
                message = {"type": message["type"], "message": ""}
            await send(message)

        await app(scope, receive, safe_send)

    return dispatch


def _serve_web(dist: Path, default: ASGIApp) -> ASGIApp:
    def serve(request: Request) -> FileResponse:
        path = request.scope["path"].lstrip("/")
        prefix = path.partition("/")[0]
        raw_path = request.scope.get("raw_path", b"").lower()
        if (
            prefix in {"api", "health", "healthz", "readyz", "docs", "openapi.json"}
            or ".." in path.split("/")
            or any(char in path for char in ("\\", ":", "\0"))
            or b"%2f" in raw_path
            or b"%5c" in raw_path
        ):
            raise HTTPException(404, "Not Found")

        try:
            target = (dist / path).resolve()
            if target.is_relative_to(dist):
                if target.is_file():
                    return FileResponse(target)
                if prefix != "assets":
                    index = (dist / "index.html").resolve()
                    if index.is_relative_to(dist) and index.is_file():
                        return FileResponse(index)
        except OSError:
            pass
        raise HTTPException(404, "Not Found")

    respond = request_response(serve)

    async def fallback(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] in {"GET", "HEAD"}:
            await respond(scope, receive, send)
        else:
            await default(scope, receive, send)

    return fallback


def create_app(
    settings: Settings | None = None, *, predictor: ScanPredictor | None = None
) -> FastAPI:
    active_settings = settings or get_settings()
    logger = configure_logging(active_settings.log_level)
    worker = ScanWorker(predictor if predictor is not None else OnnxPredictor())

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await worker.shutdown()

    application = FastAPI(
        lifespan=lifespan,
        title=active_settings.app_name,
        version=__version__,
        docs_url=None if active_settings.environment == "production" else "/docs",
        redoc_url=None,
    )
    application.add_middleware(_redact_lifespan, logger=logger)
    application.include_router(scan_routes(worker))

    @application.get("/health")
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=active_settings.app_name,
            version=__version__,
            environment=active_settings.environment,
        )

    dist = Path("web/dist").resolve()
    if dist.is_dir():
        # Use the router's fallback so API routes keep their normal method handling.
        application.router.default = _serve_web(dist, application.router.default)

    return application


app = create_app()
