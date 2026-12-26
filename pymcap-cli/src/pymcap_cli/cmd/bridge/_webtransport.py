"""WebTransport listener shared by bridge server commands."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from platformdirs import user_cache_path

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from robo_ws_bridge.webtransport import (
        WebTransportCertificate,
        WebTransportListener,
        WebTransportSession,
    )

logger = logging.getLogger(__name__)

WEBTRANSPORT_INSTALL_HINT = "uvx 'pymcap-cli[bridge-proxy,webtransport]'"


@dataclass(frozen=True, slots=True)
class WebTransportOptions:
    """Where and with which certificate to serve WebTransport.

    ``port`` ``None`` serves on the WebSocket port number (UDP instead of TCP).
    Without ``certfile`` a self-signed certificate is kept in ``certificate_dir``.
    """

    port: int | None = None
    certfile: Path | None = None
    keyfile: Path | None = None
    certificate_dir: Path | None = None

    def resolve_port(self, websocket_port: int) -> int:
        return websocket_port if self.port is None else self.port


def create_webtransport_options(
    *,
    is_enabled: bool,
    port: int | None,
    certfile: Path | None,
    keyfile: Path | None,
) -> WebTransportOptions | None:
    """Validate the ``--webtransport*`` options; ``None`` when WebTransport is off."""
    if not is_enabled:
        if port is not None or certfile is not None or keyfile is not None:
            raise ValueError(
                "--webtransport-port/--webtransport-cert/--webtransport-key "
                "conflict with --no-webtransport"
            )
        return None
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("--webtransport-port must be in [1, 65535]")
    if (certfile is None) != (keyfile is None):
        raise ValueError("--webtransport-cert and --webtransport-key must be given together")
    return WebTransportOptions(
        port=port,
        certfile=certfile,
        keyfile=keyfile,
        certificate_dir=user_cache_path("pymcap-cli") if certfile is None else None,
    )


def create_webtransport_url(origin: str, certificate: WebTransportCertificate) -> str:
    """URL to paste into Digitalis, with the certificate hash when browsers need it."""
    fragment = f"#sha256={certificate.sha256}" if certificate.needs_browser_pin else ""
    return f"{origin}/{fragment}"


def create_webtransport_listener(
    handler: Callable[[WebTransportSession], Awaitable[None]],
    *,
    host: str,
    websocket_port: int,
    options: WebTransportOptions,
    max_message_size: int | None = None,
) -> WebTransportListener | None:
    """Create a WebTransport listener, or ``None`` (logged) without its dependencies.

    Raises ValueError when the given certificate or key cannot be loaded.
    """
    try:
        from robo_ws_bridge.webtransport import (  # noqa: PLC0415
            WebTransportListener,
            load_certificate,
            load_or_create_self_signed_certificate,
        )
    except ImportError as exc:
        logger.info(
            "Serving WebSocket only: WebTransport needs Python 3.12+ on Linux x86_64/aarch64 "
            "or macOS arm64, with the webtransport extra (%s missing). Run with: %s",
            exc.name or exc,
            WEBTRANSPORT_INSTALL_HINT,
            # The console handler would drop the bracketed extras as markup.
            extra={"markup": False},
        )
        return None
    if options.certfile is not None and options.keyfile is not None:
        try:
            certificate = load_certificate(options.certfile, options.keyfile)
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"cannot load --webtransport-cert/--webtransport-key: {exc}") from exc
    else:
        assert options.certificate_dir is not None
        certificate = load_or_create_self_signed_certificate(options.certificate_dir)
    return WebTransportListener(
        handler,
        host=host,
        port=options.resolve_port(websocket_port),
        certificate=certificate,
        max_message_size=max_message_size,
    )
