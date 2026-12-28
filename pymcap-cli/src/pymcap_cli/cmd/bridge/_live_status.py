"""Live status display shared by the long-running bridge commands."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.live import Live

from pymcap_cli.log_setup import log_through

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.console import Console, RenderableType


async def show_live_status(
    console: Console,
    create_status: Callable[[], RenderableType],
    done: asyncio.Event,
    *,
    interval: float = 1.0,
    transient: bool = False,
) -> None:
    """Show ``create_status()`` until ``done`` is set, then draw it one last time.

    These displays are often watched over a weak SSH connection that also carries the
    bridge data, so an unchanged status sends nothing. Drawing happens in a thread: a
    stalled connection blocks terminal writes, which must not stop the event loop.
    """
    with (
        log_through(console),
        Live(console=console, auto_refresh=False, transient=transient) as live,
    ):
        drawn = None

        def draw_if_changed(status: RenderableType) -> None:
            nonlocal drawn
            # Rendering also waits for the console's lock, which a stalled write holds.
            lines = console.render_lines(status, pad=False)
            if lines != drawn:
                live.update(status, refresh=True)
                drawn = lines

        try:
            while not done.is_set():
                await asyncio.to_thread(draw_if_changed, create_status())
                try:
                    await asyncio.wait_for(done.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    continue
        finally:
            live.update(create_status())


__all__ = ["show_live_status"]
