import argparse
import json
from collections.abc import Sequence

from pydantic import ValidationError

from krishimitra import __version__
from krishimitra.config import get_settings, validate_host
from krishimitra.logging import UVICORN_LOG_CONFIG


def _parse_host(value: str) -> str:
    try:
        return validate_host(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an IP address or hostname") from None


def _parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an integer") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return port


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="krishimitra")
    subcommands = parser.add_subparsers(dest="command")
    subcommands.add_parser("info", help="Show runtime configuration")
    serve = subcommands.add_parser("serve", help="Start the health API")
    serve.add_argument("--host", type=_parse_host, help="Override the configured bind host")
    serve.add_argument("--port", type=_parse_port, help="Override the configured bind port")
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        settings = get_settings()
    except ValidationError:
        parser.error("Invalid configuration. Check the KrishiMitra settings.")

    if args.command == "info":
        print(
            json.dumps(
                {
                    "service": settings.app_name,
                    "version": __version__,
                    "environment": settings.environment,
                    "host": settings.host,
                    "port": settings.port,
                    "log_level": settings.log_level,
                }
            )
        )
        return 0

    import uvicorn

    from krishimitra.app import create_app

    uvicorn.run(
        create_app(settings),
        host=settings.host if args.host is None else args.host,
        port=settings.port if args.port is None else args.port,
        log_level=settings.log_level.lower(),
        log_config=UVICORN_LOG_CONFIG,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
