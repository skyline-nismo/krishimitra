import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import uvicorn
from fastapi.testclient import TestClient
from uvicorn.lifespan.on import LifespanOn
from uvicorn.protocols.http.h11_impl import H11Protocol
from uvicorn.server import ServerState

from krishimitra import __version__
from krishimitra.__main__ import main
from krishimitra.config import Settings
from krishimitra.logging import UVICORN_LOG_CONFIG


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.upper().startswith("KRISHIMITRA_"):
            monkeypatch.delenv(key)


def test_health_response() -> None:
    from krishimitra.app import create_app

    app = create_app(Settings(_env_file=None, app_name="Test service", environment="test"))
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "Test service",
        "version": __version__,
        "environment": "test",
    }


def test_health_query_is_omitted_from_uvicorn_access_logs(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from krishimitra.app import create_app

    marker = "SYNTHETIC_QUERY_SECRET"
    access_logger = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(access_logger, "handlers", [])
    monkeypatch.setattr(access_logger, "propagate", True)
    caplog.set_level(logging.INFO, logger=access_logger.name)
    app = create_app(Settings(_env_file=None, environment="test"))
    config = uvicorn.Config(app, access_log=False, log_config=None)
    response = _request_health(config, marker)
    assert response.startswith(b"HTTP/1.1 200 OK\r\n")
    assert marker not in caplog.text
    assert all(record.name != "uvicorn.access" for record in caplog.records)


def _request_health(config: uvicorn.Config, marker: str) -> bytes:
    transport = Mock(spec=asyncio.Transport)
    transport.get_extra_info.side_effect = {
        "sockname": ("127.0.0.1", 8000),
        "peername": ("127.0.0.1", 50000),
    }.get

    async def replay_request() -> None:
        server_state = ServerState()
        protocol = H11Protocol(config=config, server_state=server_state, app_state={})
        protocol.connection_made(transport)
        try:
            protocol.data_received(
                f"GET /health?token={marker} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
            )
            await asyncio.gather(*server_state.tasks)
        finally:
            protocol.connection_lost(None)

    asyncio.run(replay_request())

    return b"".join(call.args[0] for call in transport.write.call_args_list)


@pytest.fixture(
    params=[
        r"C:\Users\SYN_USER\SYN_PRIVATE_DIR\app_mod.py",
        "/home/SYN_USER/SYN_PRIVATE_DIR/app_mod.py",
    ]
)
def raise_in_module(request: pytest.FixtureRequest):
    namespace = {}
    source = "def fail(error, cause):\n    raise error from cause"
    exec(compile(source, request.param, "exec"), namespace)
    return namespace["fail"]


def _assert_safe_frame(stderr: str, stdout: str) -> None:
    output = stderr + stdout
    assert all(part not in output for part in ("SYN_USER", "SYN_PRIVATE_DIR", "C:\\", "/home/"))
    assert 'File "app_mod.py", line 2, in fail' in stderr


def test_uvicorn_redacts_unhandled_exception(
    capsys: pytest.CaptureFixture[str], raise_in_module
) -> None:
    async def failing_app(scope, receive, send):
        try:
            raise ValueError("SYNTHETIC_CAUSE")
        except ValueError as cause:
            error = RuntimeError("SYNTHETIC_MESSAGE")
            error.add_note("SYNTHETIC_NOTE")
            raise_in_module(error, cause)

    with patch("uvicorn.run") as run:
        assert main(["serve"]) == 0

    # Keep Uvicorn's dictConfig from closing pytest's handlers or replacing other loggers.
    with (
        patch.dict(logging.Logger.manager.loggerDict, clear=True),
        patch("logging.config._clearExistingHandlers"),
    ):
        config = uvicorn.Config(failing_app, **run.call_args.kwargs)
        response = _request_health(config, "SYNTHETIC_QUERY")
        logging.getLogger("uvicorn").warning("token=SYNTHETIC_TOKEN")

    assert response.startswith(b"HTTP/1.1 500")
    stdout, output = capsys.readouterr()
    _assert_safe_frame(output, stdout)
    assert "token=[REDACTED]" in output
    assert "RuntimeError" in output and 'test_health_api.py", line ' in output
    assert "in failing_app" in output
    assert "SYNTHETIC_" not in output


@pytest.mark.parametrize("phase", ["startup", "shutdown"])
def test_uvicorn_redacts_lifespan_failure(
    phase: str, capsys: pytest.CaptureFixture[str], raise_in_module
) -> None:
    @asynccontextmanager
    async def failing_lifespan(app):
        if phase == "shutdown":
            yield
        try:
            raise ValueError("SYNTHETIC_CAUSE")
        except ValueError as cause:
            error = RuntimeError("SYNTHETIC_MESSAGE")
            error.add_note("SYNTHETIC_NOTE")
            raise_in_module(error, cause)  # SYNTHETIC_SOURCE

    async def exercise(config: uvicorn.Config) -> None:
        runner = LifespanOn(config)
        await runner.startup()
        if phase == "shutdown":
            assert not runner.should_exit
            await runner.shutdown()
        assert runner.should_exit
        assert runner.startup_failed if phase == "startup" else runner.shutdown_failed

    with (
        patch.dict(logging.Logger.manager.loggerDict, clear=True),
        patch("logging.config._clearExistingHandlers"),
        patch("uvicorn.run") as run,
    ):
        assert main(["serve"]) == 0
        app = run.call_args.args[0]
        app.router.lifespan_context = failing_lifespan
        asyncio.run(exercise(uvicorn.Config(app, **run.call_args.kwargs)))

    stdout, output = capsys.readouterr()
    _assert_safe_frame(output, stdout)
    assert "SYNTHETIC_" not in output
    assert "ERROR krishimitra:" in output and "RuntimeError" in output
    assert 'test_health_api.py", line ' in output and "in failing_lifespan" in output


def test_docs_visibility() -> None:
    from krishimitra.app import create_app

    with TestClient(create_app(Settings(_env_file=None, environment="development"))) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 404
    with TestClient(create_app(Settings(_env_file=None, environment="production"))) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404


def test_cli_info(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("KRISHIMITRA_APP_NAME", "Test service")
    monkeypatch.setenv("KRISHIMITRA_ENVIRONMENT", "test")
    monkeypatch.setenv("KRISHIMITRA_HOST", "localhost")
    monkeypatch.setenv("KRISHIMITRA_PORT", "9000")
    monkeypatch.setenv("KRISHIMITRA_LOG_LEVEL", "warning")

    assert main(["info"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "service": "Test service",
        "version": __version__,
        "environment": "test",
        "host": "localhost",
        "port": 9000,
        "log_level": "WARNING",
    }


def test_cli_without_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: krishimitra" in capsys.readouterr().out


def test_cli_invalid_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("KRISHIMITRA_PORT", "SYNTHETIC_INVALID_PORT")
    with patch("uvicorn.run") as run, pytest.raises(SystemExit) as error:
        main(["serve"])

    run.assert_not_called()
    assert error.value.code == 2
    output = capsys.readouterr()
    assert "Invalid configuration" in output.err
    assert "SYNTHETIC_INVALID_PORT" not in output.err + output.out


@pytest.mark.parametrize(
    ("overrides", "host", "port"),
    [
        ([], "127.0.0.1", 8000),
        (["--host", "localhost", "--port", "9000"], "localhost", 9000),
        (["--host", "::1"], "::1", 8000),
    ],
)
def test_cli_serve(overrides: list[str], host: str, port: int) -> None:
    with patch("uvicorn.run") as run:
        assert main(["serve", *overrides]) == 0

    run.assert_called_once()
    assert run.call_args.kwargs == {
        "host": host,
        "port": port,
        "log_level": "info",
        "log_config": UVICORN_LOG_CONFIG,
        "access_log": False,
    }
    with TestClient(run.call_args.args[0]) as client:
        assert client.get("/health").status_code == 200


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--host", ""),
        ("--host", "   "),
        ("--host", "bad host"),
        ("--host", "SYNTHETIC_INVALID_HOST!"),
        ("--host", "999.999.999.999"),
        ("--host", "127.0.0.256"),
        ("--host", "0"),
        ("--host", "0.0.0"),
        ("--host", "0127.0.0.1"),
        ("--port", "0"),
        ("--port", "65536"),
        ("--port", "invalid"),
        ("--port", "SYNTHETIC_INVALID_PORT"),
    ],
)
def test_cli_serve_rejects_invalid_overrides(
    option: str, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with patch("uvicorn.run") as run, pytest.raises(SystemExit) as error:
        main(["serve", option, value])

    assert error.value.code == 2
    output = capsys.readouterr()
    assert option in output.err
    assert "SYNTHETIC_" not in output.out + output.err
    run.assert_not_called()
