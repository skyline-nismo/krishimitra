import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from krishimitra.config import Settings, get_settings


@pytest.fixture(autouse=True)
def clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.upper().startswith("KRISHIMITRA_"):
            monkeypatch.delenv(key)


def test_safe_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_name == "KrishiMitra"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.environment == "development"
    assert settings.log_level == "INFO"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KRISHIMITRA_APP_NAME", "Test service")
    monkeypatch.setenv("KRISHIMITRA_HOST", "localhost")
    monkeypatch.setenv("KRISHIMITRA_PORT", "9000")
    monkeypatch.setenv("KRISHIMITRA_ENVIRONMENT", "  TeSt  ")
    monkeypatch.setenv("KRISHIMITRA_LOG_LEVEL", "  deBug  ")

    assert Settings(_env_file=None).model_dump() == {
        "app_name": "Test service",
        "host": "localhost",
        "port": 9000,
        "environment": "test",
        "log_level": "DEBUG",
    }


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("KRISHIMITRA_PORT", "0", "port"),
        ("KRISHIMITRA_PORT", "65536", "port"),
        ("KRISHIMITRA_LOG_LEVEL", "verbose", "log_level"),
        ("KRISHIMITRA_ENVIRONMENT", "staging", "environment"),
    ],
)
def test_invalid_settings(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None)


def test_validation_error_hides_input() -> None:
    with pytest.raises(ValidationError, match="port") as error:
        Settings(_env_file=None, port="SYNTHETIC_INVALID_PORT")
    assert "SYNTHETIC_INVALID_PORT" not in str(error.value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("localhost", "localhost"),
        ("::1", "::1"),
        ("api.local", "api.local"),
        ("node1.internal", "node1.internal"),
        ("  api-1.Example  ", "api-1.Example"),
        ("a" * 63 + ".local", "a" * 63 + ".local"),
    ],
)
def test_valid_hosts(value: str, expected: str) -> None:
    assert Settings(_env_file=None, host=value).host == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "bad host",
        "http://127.0.0.1",
        "-bad.local",
        "bad.local:8000",
        "bad.local/path",
        "[::1]",
        "bad.local\n",
        "bad\x00.local",
        "bad..local",
        "999.999.999.999",
        "127.0.0.256",
        "0",
        "0.0.0",
        "0127.0.0.1",
        "0x7f000001",
        "0X7f.0x1",
        "example.123",
        "a" * 64 + ".local",
        ".".join(["a" * 63] * 4),
        b"localhost",
        123,
    ],
)
def test_invalid_hosts(value: object) -> None:
    with pytest.raises(ValidationError, match="host"):
        Settings(_env_file=None, host=value)


@pytest.mark.parametrize("port", [1, 65535])
def test_port_boundaries(port: int) -> None:
    assert Settings(_env_file=None, port=port).port == port


def test_unknown_env(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = Settings(_env_file=None)
    monkeypatch.setenv("KRISHIMITRA_UNKNOWN", "unused")
    assert Settings(_env_file=None).model_dump() == baseline.model_dump()


def test_get_settings_loads_fresh_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    original = get_settings()
    monkeypatch.setenv("KRISHIMITRA_PORT", "9001")

    assert original.port == 8000
    assert get_settings().port == 9001
