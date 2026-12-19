import argparse
import os
from pathlib import Path


def _configure_for_ssh() -> None:
    if os.environ.get("SSH_CONNECTION"):
        os.environ.setdefault("TEXTUAL_FPS", "5")
        os.environ.setdefault("TEXTUAL_ANIMATIONS", "none")


def main() -> None:
    _configure_for_ssh()

    parser = argparse.ArgumentParser(description="Digitalis - MCAP Topic Browser")
    parser.add_argument(
        "file_or_url",
        help="Path to MCAP file, WebSocket URL (ws://) or WebTransport URL (https://) to browse",
        default="ws://localhost:8765",
    )
    parser.add_argument(
        "--certificate",
        type=Path,
        help=(
            "PEM certificate a WebTransport server must present, such as the bridge's "
            "self-signed one. Default: trust the system roots."
        ),
    )
    args = parser.parse_args()

    # Imported here so env vars set above land before textual reads them at import time.
    from digitalis._runtime import DigitalisApp, configure_logging  # noqa: PLC0415

    configure_logging()
    DigitalisApp(args.file_or_url, certificate_file=args.certificate).run()


if __name__ == "__main__":
    main()
