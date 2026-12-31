import base64
import io
import logging
from collections.abc import Callable
from unittest.mock import Mock
from uuid import uuid4

import pytest

from krishimitra.logging import SecretRedactionFilter, configure_logging

SENSITIVE_KEYS = ["authorization", "api_key", "token", "secret", "password"]
ALT_SPACES = ["\u00a0", "\u2009", "\u202f", "\x0b", "\x0c"]


@pytest.fixture
def log_stream() -> tuple[logging.Logger, io.StringIO]:
    output = io.StringIO()
    logger = logging.Logger("redaction-test")
    handler = logging.StreamHandler(output)
    handler.addFilter(SecretRedactionFilter())
    logger.addHandler(handler)
    return logger, output


@pytest.mark.parametrize("key", SENSITIVE_KEYS)
@pytest.mark.parametrize("separator", ["=", ":"])
def test_redacts_sensitive_assignments(
    log_stream: tuple[logging.Logger, io.StringIO], key: str, separator: str
) -> None:
    logger, output = log_stream
    logger.warning("%s %s fixture-private", key.upper(), separator)

    assert output.getvalue() == f"{key.upper()} {separator} [REDACTED]\n"


@pytest.mark.parametrize(
    ("message", "args", "expected"),
    [
        ("Bearer %s", ("fixture-private",), "Bearer [REDACTED]"),
        ("Bearer token=fixture-private with spaces", (), "Bearer [REDACTED] token=[REDACTED]"),
        ("bAsIc fixture-private", (), "bAsIc [REDACTED]"),
        ("Authorization: Basic fixture-private", (), "Authorization: [REDACTED]"),
        ("Authorization: Bearer [REDACTED] fixture-private", (), "Authorization: [REDACTED]"),
        (
            "Authorization: Bearer b'fixture-private, extra'; ok",
            (),
            "Authorization: [REDACTED]; ok",
        ),
        (
            "Authorization = Digest fixture-private extra; status=ok",
            (),
            "Authorization = [REDACTED]; status=ok",
        ),
        ("password=fixture-private with spaces", (), "password=[REDACTED]"),
        ("secret=[REDACTED] fixture-private extra", (), "secret=[REDACTED]"),
        ("secret='fixture-private, unfinished\nstatus=ok", (), "secret=[REDACTED]\nstatus=ok"),
        ('secret="fixture-private, unfinished', (), "secret=[REDACTED]"),
        (
            r"""password="fixture-private\"; still private" secret='fixture-private, extra' """,
            (),
            "password=[REDACTED] secret=[REDACTED] ",
        ),
        (
            "headers=%s",
            ({"Authorization": "Bearer fixture-private"},),
            "headers={'Authorization': [REDACTED]}",
        ),
        (b"token=fixture-private with spaces", (), "b'token=[REDACTED]"),
        ("%s", (b"token=fixture-private with spaces",), "b'token=[REDACTED]"),
        (
            "%(payload)s",
            ({"payload": b"token=fixture-private with spaces"},),
            "b'token=[REDACTED]",
        ),
        ("password=%s", (b"fixture-private with spaces",), "password=[REDACTED]"),
        (
            "token=fixture-private , secret=fixture-private; password=fixture-private&"
            "api_key=fixture-private\rauthorization=fixture-private\nstatus=ok",
            (),
            "token=[REDACTED] , secret=[REDACTED]; password=[REDACTED]&"
            "api_key=[REDACTED]\rauthorization=[REDACTED]\nstatus=ok",
        ),
    ],
)
def test_redacts_secrets_in_emitted_logs(
    log_stream: tuple[logging.Logger, io.StringIO],
    message: str | bytes,
    args: tuple[object, ...],
    expected: str,
) -> None:
    logger, output = log_stream
    logger.warning(message, *args)

    assert "fixture-private" not in output.getvalue()
    assert output.getvalue() == f"{expected}\n"


def test_preserves_benign_logs(log_stream: tuple[logging.Logger, io.StringIO]) -> None:
    logger, output = log_stream
    logger.warning("Service started on %s", "localhost")

    assert output.getvalue() == "Service started on localhost\n"


@pytest.fixture(params=["direct", "positional", "mapping"])
def emit(
    log_stream: tuple[logging.Logger, io.StringIO], request: pytest.FixtureRequest
) -> Callable[[str], str]:
    logger, output = log_stream

    def log_message(message: str) -> str:
        if request.param == "direct":
            logger.warning(message)
        elif request.param == "positional":
            logger.warning("%s", message)
        else:
            logger.warning("%(message)s", {"message": message})
        return output.getvalue()

    return log_message


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Bearer [REDACTED] SYNTHETIC_AUTH_MARKER, ok", "Bearer [REDACTED], ok"),
        ("Basic [REDACTED]SYNTHETIC_AUTH_MARKER; ok", "Basic [REDACTED]; ok"),
        ("Bearer b'fixture SYNTHETIC_AUTH_MARKER'&ok", "Bearer [REDACTED]&ok"),
        ('Basic b"fixture; SYNTHETIC_AUTH_MARKER" tail', "Basic [REDACTED]"),
        ("Bearer 'fixture, SYNTHETIC_AUTH_MARKER\rstatus=ok", "Bearer [REDACTED]\rstatus=ok"),
        ('Basic "fixture& SYNTHETIC_AUTH_MARKER\nstatus=ok', "Basic [REDACTED]\nstatus=ok"),
        ("bearer fixture SYNTHETIC_AUTH_MARKER", "bearer [REDACTED]"),
        ("basic fixture1 SYNTHETIC_AUTH_MARKER", "basic [REDACTED]"),
        ("Basic health check passed", "Basic health check passed"),
        ("Basic startup complete", "Basic startup complete"),
        ("Basic abcde", "Basic abcde"),
        ("notBearer value my_token=public", "notBearer value my_token=public"),
        ("btoken=public xb'token'=public", "btoken=public xb'token'=public"),
        ("token=\nnext line", "token=[REDACTED]\nnext line"),
        ("Bearer\rnext line", "Bearer\rnext line"),
        ("token=first Bearer 'pre, private'", "token=[REDACTED] Bearer [REDACTED]"),
        ("token=first Basic b'pre; private'", "token=[REDACTED] Basic [REDACTED]"),
        ("Bearer\t[REDACTED]B'pre& private'", "Bearer [REDACTED]"),
        ("secret=b'pre\\\nstatus=ok", "secret=[REDACTED]\nstatus=ok"),
    ],
)
def test_standalone_auth_redaction(emit: Callable[[str], str], message: str, expected: str) -> None:
    assert emit(message) == f"{expected}\n"


@pytest.mark.parametrize("chunk", ["jjj", "\u00a9a", "\u00aba"])
def test_lowercase_basic_credential(emit: Callable[[str], str], chunk: str) -> None:
    pair = "j:Z" + chunk * 4
    assert pair.isprintable()
    token = base64.b64encode(pair.encode("utf-8")).decode("ascii")
    assert token.isalpha() and token.islower()
    assert base64.b64decode(token, validate=True).decode("utf-8") == pair

    assert emit(f"Basic {token}") == "Basic [REDACTED]\n"


@pytest.mark.parametrize("key", SENSITIVE_KEYS)
@pytest.mark.parametrize("opening", ["b'", 'b"', "B'", 'B"'])
@pytest.mark.parametrize("as_bytes", [False, True])
def test_bytes_mapping_keys(
    emit: Callable[[str], str], key: str, opening: str, as_bytes: bool
) -> None:
    marker = "SYNTHETIC_MAPPING_MARKER"
    value = f"pre,;& {marker}"
    payload = {key.encode(): value.encode() if as_bytes else value}
    rendered_key = f"{opening}{key}{opening[-1]}"
    rendered = repr(payload).replace(repr(key.encode()), rendered_key)
    output = emit(f"payload={rendered}")

    assert marker not in output
    assert output == f"payload={{{rendered_key}: [REDACTED]}}\n"


@pytest.mark.parametrize("space", ALT_SPACES)
@pytest.mark.parametrize("key", SENSITIVE_KEYS)
def test_assignment_whitespace(emit: Callable[[str], str], space: str, key: str) -> None:
    prefix = f"{key}{space}={space}"
    output = emit(f'{prefix}first{space}password="pre, SYNTHETIC_SPACE_MARKER"')
    assert output == f"{prefix}[REDACTED]{space}password=[REDACTED]\n"


@pytest.mark.parametrize("space", ALT_SPACES)
@pytest.mark.parametrize("scheme", ["Basic", "Bearer"])
def test_scheme_whitespace(emit: Callable[[str], str], space: str, scheme: str) -> None:
    output = emit(f"{scheme}{space}SYNTHETIC_AUTH_MARKER{space}secret=b'pre; SYNTHETIC_MARKER'")
    assert output == f"{scheme} [REDACTED]{space}secret=[REDACTED]\n"


@pytest.mark.parametrize("scheme", ["Basic", "Bearer"])
def test_authorization_scheme(emit: Callable[[str], str], scheme: str) -> None:
    assert emit(f"Authorization: {scheme} SYNTHETIC_MARKER") == "Authorization: [REDACTED]\n"


@pytest.mark.parametrize(
    ("first", "redacted"),
    [
        ("token=first", "token=[REDACTED]"),
        ("Bearer first", "Bearer [REDACTED]"),
        ("token=", "token= [REDACTED]"),
        ("Bearer", "Bearer [REDACTED]"),
    ],
)
@pytest.mark.parametrize("key", SENSITIVE_KEYS)
@pytest.mark.parametrize("delimiter", [",", ";", "&"])
@pytest.mark.parametrize("opening", ['"', "'", "b'", 'B"'])
def test_adjacent_quoted_assignments(
    emit: Callable[[str], str], first: str, redacted: str, key: str, delimiter: str, opening: str
) -> None:
    marker = "SYNTHETIC_ADJACENT_MARKER"
    quote = opening[-1]
    value = f"{opening}pre\\{quote}{delimiter} {marker}{quote}"
    output = emit(f"{first} {key}={value}; ok")

    assert marker not in output
    assert output == f"{redacted} {key}=[REDACTED]; ok\n"


@pytest.mark.parametrize("first", ["token=", "Bearer"])
@pytest.mark.parametrize("key", SENSITIVE_KEYS)
@pytest.mark.parametrize("opening", ["'", '"', "b'", 'B"'])
def test_first_segment_quoted_key(
    emit: Callable[[str], str], first: str, key: str, opening: str
) -> None:
    field = f"{opening}{key}{opening[-1]}"
    output = emit(f"{first} {field}: b'pre,;& SYNTHETIC_MARKER'")
    assert output == f"{first} [REDACTED] {field}: [REDACTED]\n"


@pytest.mark.parametrize("prefix", ["Bearer ", "Basic ", "password="])
@pytest.mark.parametrize("delimiter", [",", ";", "&"])
def test_redacted_prefix_with_bytes(
    emit: Callable[[str], str], prefix: str, delimiter: str
) -> None:
    marker = "SYNTHETIC_BYTES_MARKER"
    value = f"pre{delimiter} {marker}".encode()
    output = emit(f"{prefix}[REDACTED] {value!r}&ok")

    assert marker not in output
    assert output == f"{prefix}[REDACTED]&ok\n"


@pytest.mark.parametrize(
    ("message", "args"),
    [
        ("Progress %d", ("fixture-private",)),
        ("Progress %s %", ("fixture-private",)),
        ("Progress %(missing)s", ({"other": "fixture-private"},)),
        ("Progress %s %s", ("fixture-private",)),
    ],
)
def test_redacts_formatting_errors(
    log_stream: tuple[logging.Logger, io.StringIO], message: str, args: tuple[object, ...]
) -> None:
    logger, output = log_stream
    logger.warning(message, *args)

    assert "fixture-private" not in output.getvalue()
    assert output.getvalue() == "[LOG FORMAT ERROR: message redacted]\n"


@pytest.mark.parametrize(("specifier", "value"), [("%c", 0x110000), ("%f", 10**400)])
def test_redacts_formatting_overflow(
    log_stream: tuple[logging.Logger, io.StringIO], specifier: str, value: int
) -> None:
    logger, output = log_stream
    marker = "SYNTHETIC_FORMAT_MARKER"
    record = logger.makeRecord(
        logger.name, logging.WARNING, __file__, 0, f"%s {specifier}", (marker, value), None
    )
    logger.handle(record)

    assert record.args is None
    assert marker not in output.getvalue()
    assert output.getvalue() == "[LOG FORMAT ERROR: message redacted]\n"


def test_configure_logging_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = logging.getLogger("krishimitra")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logger.level)
    monkeypatch.setattr(logger, "propagate", logger.propagate)

    assert configure_logging() is logger
    (handler,) = logger.handlers
    assert configure_logging("DEBUG") is logger
    assert logger.handlers == [handler]
    assert logger.level == logging.DEBUG
    assert any(isinstance(item, SecretRedactionFilter) for item in handler.filters)


@pytest.fixture
def configured_log_stream(monkeypatch: pytest.MonkeyPatch) -> tuple[logging.Logger, io.StringIO]:
    logger = logging.getLogger("krishimitra")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logger.level)
    monkeypatch.setattr(logger, "propagate", logger.propagate)
    configure_logging()
    (handler,) = logger.handlers
    output = io.StringIO()
    handler.setStream(output)
    return logger, output


@pytest.mark.parametrize("cached", [False, True])
def test_exception_traceback_omits_sensitive_values(
    configured_log_stream: tuple[logging.Logger, io.StringIO], cached: bool
) -> None:
    logger, stream = configured_log_stream
    credential, connection, request, image, note = (uuid4().hex for _ in range(5))
    if cached:
        logger.handlers.insert(0, logging.StreamHandler(io.StringIO()))

    try:
        try:
            raise ValueError(f"request={request}; uploaded image={image.encode()!r}")
        except ValueError as cause:
            error = RuntimeError(
                f"password={credential}; postgresql://user:{connection}@localhost/db"
            )
            error.add_note(note)
            raise error from cause
    except RuntimeError:
        logger.exception("Scan failed")

    output = stream.getvalue()
    assert "Traceback (most recent call last):" in output
    assert all(value not in output for value in (credential, connection, request, image, note))


def test_ordinary_exception_keeps_diagnostics(
    configured_log_stream: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = configured_log_stream
    try:
        raise LookupError("missing crop")  # SYNTHETIC_TRACEBACK_SOURCE
    except LookupError:
        logger.exception("Could not load crop %s", "wheat")

    output = stream.getvalue()
    assert "ERROR krishimitra: Could not load crop wheat\n" in output
    assert "Traceback (most recent call last):" in output
    assert "test_logging.py" in output
    assert "in test_ordinary_exception_keeps_diagnostics" in output
    assert "LookupError" in output
    assert "SYNTHETIC_TRACEBACK_SOURCE" not in output


@pytest.mark.parametrize(
    ("filename", "basename"),
    [
        (r"C:\Users\SYN_USER\SYN_PRIVATE_DIR\app_mod.py", "app_mod.py"),
        ("/home/SYN_USER/SYN_PRIVATE_DIR/app_mod.py", "app_mod.py"),
        ("SYN_PRIVATE_DIR\\nested/app_mod.py/\\", "app_mod.py"),
        ("<string>", "<string>"),
        ("<synthetic.py>", "<synthetic.py>"),
        ("/", "<unknown>"),
    ],
)
def test_traceback_hides_directories(
    configured_log_stream: tuple[logging.Logger, io.StringIO], filename: str, basename: str
) -> None:
    logger, stream = configured_log_stream
    code = compile("def fail():\n    raise LookupError\nfail()", filename, "exec")
    try:
        exec(code, {})
    except LookupError:
        logger.exception("Scan failed")

    output = stream.getvalue()
    assert all(part not in output for part in ("SYN_USER", "SYN_PRIVATE_DIR", "C:\\", "/home/"))
    assert f'File "{basename}", line 2, in fail' in output
    assert "LookupError" in output


def test_stack_info_omits_source_lines(
    configured_log_stream: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = configured_log_stream
    logger.warning("Checking crop", stack_info=True)  # SYNTHETIC_STACK_SOURCE
    try:
        raise RuntimeError("SYNTHETIC_MESSAGE")
    except RuntimeError:
        logger.exception("Scan failed", stack_info=True)  # SYNTHETIC_EXCEPTION_SOURCE

    output = stream.getvalue()
    assert "Checking crop" in output and "RuntimeError" in output
    assert "SYNTHETIC_" not in output


def test_failed_write_does_not_dump_exception(
    configured_log_stream: tuple[logging.Logger, io.StringIO], capsys: pytest.CaptureFixture[str]
) -> None:
    logger, _ = configured_log_stream
    broken = Mock()
    broken.write.side_effect = OSError("SYNTHETIC_WRITE_ERROR")
    logger.handlers[0].setStream(broken)
    try:
        error = RuntimeError("SYNTHETIC_MESSAGE")
        error.add_note("SYNTHETIC_NOTE")
        raise error
    except RuntimeError:
        logger.exception("Scan failed")

    broken.write.assert_called_once()
    assert "SYNTHETIC_" not in capsys.readouterr().err


def test_nested_group_and_implicit_context(
    configured_log_stream: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = configured_log_stream
    member = ValueError("SYNTHETIC_MEMBER")
    member.add_note("SYNTHETIC_MEMBER_NOTE")
    nested = ExceptionGroup("SYNTHETIC_INNER", [member])
    try:
        try:
            raise RuntimeError("SYNTHETIC_CONTEXT")
        finally:
            raise ExceptionGroup("SYNTHETIC_OUTER", [nested])
    except ExceptionGroup:
        logger.exception("Scan failed")

    output = stream.getvalue()
    assert "ExceptionGroup" in output
    assert "SYNTHETIC_" not in output


def test_cached_exception_without_exc_info(
    configured_log_stream: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = configured_log_stream
    record = logger.makeRecord(logger.name, logging.ERROR, __file__, 1, "Failed", (), None)
    record.exc_text = "SYNTHETIC_CACHED_TRACEBACK"
    logger.handle(record)
    assert "Failed" in stream.getvalue()
    assert "SYNTHETIC_CACHED_TRACEBACK" not in stream.getvalue()


def test_format_failure_still_redacts_exception(
    configured_log_stream: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = configured_log_stream
    try:
        raise ValueError("SYNTHETIC_MESSAGE")
    except ValueError:
        logger.exception("Count %d", "SYNTHETIC_ARGUMENT")

    output = stream.getvalue()
    assert "LOG FORMAT ERROR" in output and "ValueError" in output
    assert "SYNTHETIC_" not in output
