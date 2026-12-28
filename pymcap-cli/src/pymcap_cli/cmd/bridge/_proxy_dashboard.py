"""Compact live terminal dashboard for `pymcap-cli bridge proxy`."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from pymcap_cli.cmd.bridge._live_status import show_live_status

if TYPE_CHECKING:
    from rich.console import Console

    from pymcap_cli.cmd.bridge.proxy import BridgeProxy

_REFRESH_INTERVAL = 2.0


class ProxyDashboard:
    """Render the proxy's counters as a single self-refreshing Rich panel."""

    def __init__(self, bridge: BridgeProxy, console: Console) -> None:
        self._bridge = bridge
        self._console = console

    def _render(self) -> Panel:
        snap = self._bridge.snapshot()
        metrics = self._bridge.metrics
        status = (
            Text("● connected", style="green")
            if snap.upstream_connected
            else Text("● disconnected", style="red")
        )
        send_drops = self._bridge.downstream_server.dropped_frames
        dropped = metrics.transform_queue_drops + metrics.adaptive_frames_dropped + send_drops
        errors = metrics.transform_errors

        grid = Table.grid(padding=(0, 2))
        grid.add_column(justify="right", style="bold cyan")
        grid.add_column()
        grid.add_row("Upstream", Text(self._bridge.upstream_url))
        grid.add_row("Status", status)
        grid.add_row("Clients", str(snap.client_count))
        grid.add_row(
            "Channels",
            f"{snap.upstream_channels} in · {snap.transformed_channels} transformed",
        )
        grid.add_row("Received", f"{metrics.upstream_messages_received:,}")
        grid.add_row("Throttled", f"{metrics.upstream_messages_throttled:,}")
        grid.add_row(
            "Dropped",
            f"{dropped:,} (transform {metrics.transform_queue_drops:,} · "
            f"adaptive {metrics.adaptive_frames_dropped:,} · send {send_drops:,})",
        )
        grid.add_row("Errors", Text(f"{errors:,}", style="red" if errors else "dim"))
        grid.add_row("Adaptive downgraded", f"{snap.downgraded_channels:,}")
        # A full-width box costs several times the bytes, and its lines wrap when the
        # terminal gets narrower, which leaves parts of it behind.
        return Panel(
            grid,
            title="pymcap-cli bridge proxy",
            border_style="cyan",
            padding=(0, 1),
            expand=False,
        )

    async def run(self) -> None:
        """Refresh the panel until cancelled; clears itself on exit."""
        await show_live_status(
            self._console,
            self._render,
            asyncio.Event(),
            interval=_REFRESH_INTERVAL,
            transient=True,
        )


__all__ = ["ProxyDashboard"]
