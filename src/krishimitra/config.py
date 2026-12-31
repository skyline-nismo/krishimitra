import re
from ipaddress import ip_address
from typing import Literal
from unicodedata import category

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["Settings", "get_settings", "validate_host"]

_HOST_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_NUMERIC_HOST_LABEL = re.compile(r"[0-9]+|0[xX][0-9a-fA-F]+")


def validate_host(value: str) -> str:
    if not isinstance(value, str) or any(category(char) == "Cc" for char in value):
        raise ValueError("Host must be a string without control characters")

    host = value.strip()
    if (
        not host
        or any(char.isspace() or char in "/\\[]" for char in host)
        or ":" in host.partition("%")[2]
    ):
        raise ValueError("Host must be an IPv4 address, IPv6 address, or hostname")

    try:
        ip_address(host)
    except ValueError:
        labels = host.split(".")
        if (
            len(host) > 253
            or not all(_HOST_LABEL.fullmatch(label) for label in labels)
            or labels[-1].isdigit()
            or all(_NUMERIC_HOST_LABEL.fullmatch(label) for label in labels)
        ):
            raise ValueError("Host must be an IPv4 address, IPv6 address, or hostname") from None

    return host


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KRISHIMITRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        hide_input_in_errors=True,
        extra="ignore",
    )

    app_name: str = "KrishiMitra"
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)

    @field_validator("host", mode="before")
    @classmethod
    def normalize_host(cls, value: str) -> str:
        return validate_host(value)

    @field_validator("environment", mode="before")
    @classmethod
    def normalize_environment(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value


def get_settings() -> Settings:
    return Settings()
