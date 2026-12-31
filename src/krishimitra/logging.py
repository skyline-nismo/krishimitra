import base64
import binascii
import logging
import ntpath
import re
import traceback

_REDACTED = "[REDACTED]"
_DELIMITERS = "\r\n,;&"
_TRIGGER = re.compile(
    r"""(?:b?(?P<quote>['"]))?"""
    r"(?:api_key|token|secret|password|authorization)(?(quote)(?P=quote))"
    r"[^\S\r\n]*+[:=][^\S\r\n]*+"
    r"|(?P<scheme>Bearer|Basic)[^\S\r\n]++(?=[^\s,;&])",
    re.IGNORECASE,
)
_LOWERCASE_TOKEN = re.compile(r"[a-z]++(?=[\s,;&]|\Z)")
_HANDLER_NAME = "krishimitra.console"


def _basic_credential(text: str, pos: int) -> bool:
    # Quotes, bytes, redaction markers and other non-lowercase tokens are sensitive.
    word = _LOWERCASE_TOKEN.match(text, pos)
    if word is None:
        return True
    token = word.group()
    if len(token) < 4:
        return False
    try:
        raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
        decoded = raw.decode("utf-8")
    except binascii.Error, UnicodeDecodeError:
        return False
    return ":" in decoded and decoded.isprintable()


def _trigger(text: str, pos: int) -> re.Match[str] | None:
    if pos and (text[pos - 1].isalnum() or text[pos - 1] == "_"):
        return None
    match = _TRIGGER.match(text, pos)
    if match and match["scheme"] and match["scheme"].lower() == "basic":
        if not _basic_credential(text, match.end()):
            return None
    return match


def _consume_quoted(text: str, pos: int) -> int:
    quote = text[pos]
    pos += 1
    while pos < len(text) and text[pos] not in "\r\n":
        char = text[pos]
        pos += 1
        if char == quote:
            break
        if char == "\\" and pos < len(text) and text[pos] not in "\r\n":
            pos += 1
    return pos


def _consume_value(text: str, pos: int) -> int:
    start = pos
    while pos < len(text):
        ws_start = pos
        while pos < len(text) and text[pos].isspace() and text[pos] not in ("\r", "\n"):
            pos += 1
        if pos == len(text) or text[pos] in _DELIMITERS:
            return ws_start
        # An assignment always starts a new field. An initial auth scheme belongs to the value.
        match = _trigger(text, pos)
        if match and (match["scheme"] is None or ws_start > start):
            return ws_start

        if text.startswith(_REDACTED, pos):
            pos += len(_REDACTED)
            continue
        if text.startswith(("b'", 'b"', "B'", 'B"'), pos):
            pos += 1
        if text[pos] in "'\"":
            pos = _consume_quoted(text, pos)
        else:
            while pos < len(text) and not text[pos].isspace() and text[pos] not in _DELIMITERS:
                pos += 1
    return pos


def _redact_text(text: str) -> str:
    parts = []
    i = unchanged = 0
    while i < len(text):
        match = _trigger(text, i)
        if match is None:
            i += 1
            continue
        # An empty field can end exactly where the next assignment begins.
        parts.append(" " if parts and unchanged == i else text[unchanged:i])
        parts.append(match["scheme"] + " " if match["scheme"] else match.group())
        parts.append(_REDACTED)
        i = _consume_value(text, match.end())
        # Retain the closing brace after a quoted mapping entry.
        if match["quote"] and text[i - 2 : i] in ("'}", '"}'):
            parts.append("}")
        unchanged = i
    parts.append(text[unchanged:])
    return "".join(parts)


class SecretRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except TypeError, ValueError, KeyError, OverflowError:
            record.msg = "[LOG FORMAT ERROR: message redacted]"
        else:
            record.msg = _redact_text(message)
        record.args = None
        record.stack_info = None

        # Exception messages, notes and source lines can contain unlabelled private data.
        if record.exc_info:
            _, error, tb = record.exc_info
            lines = []
            if tb is not None:
                lines.append("Traceback (most recent call last):")
                for frame, lineno in traceback.walk_tb(tb):
                    code = frame.f_code
                    filename = ntpath.basename(code.co_filename.rstrip("/\\")) or "<unknown>"
                    lines.append(f'  File "{filename}", line {lineno}, in {code.co_name}')
            lines.append(f"{type(error).__qualname__}: [exception details redacted]")
            record.exc_text = "\n".join(lines)
        elif record.exc_text:
            record.exc_text = "[exception details redacted]"
        return True


class _SafeStreamHandler(logging.StreamHandler):
    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        self.addFilter(SecretRedactionFilter())

    def handleError(self, record: logging.LogRecord) -> None:
        # The default fallback prints the original exception chain directly to stderr.
        pass


UVICORN_LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"()": _SafeStreamHandler}},
    "loggers": {
        name: {"handlers": ["console"], "level": "INFO", "propagate": False}
        for name in ("uvicorn", "uvicorn.error")
    },
}


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("krishimitra")
    logger.setLevel(level)
    logger.propagate = False

    if not any(handler.get_name() == _HANDLER_NAME for handler in logger.handlers):
        handler = _SafeStreamHandler()
        handler.set_name(_HANDLER_NAME)
        logger.addHandler(handler)

    return logger
