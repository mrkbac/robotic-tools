"""Logging setup for pymcap-cli.

Two output channels:
- ``OUT`` writes results (tables, JSON, file dumps) to stdout so piping works.
- ``ERR`` writes diagnostics, status, errors, and progress bars to stderr.

`setup_logging` wires a single `RichHandler` onto the ``pymcap_cli`` package
logger; it is idempotent so test suites can call it repeatedly.

Tests should prefer ``caplog`` for log assertions and ``capsys`` for stdout
result assertions.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from logging.handlers import QueueHandler, QueueListener
from queue import SimpleQueue
from typing import TYPE_CHECKING

from rich.console import Console
from rich.errors import MarkupError
from rich.logging import RichHandler
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Generator

    from rich.console import ConsoleRenderable

OUT = Console()
ERR = Console(stderr=True)

_PACKAGE_LOGGER = "pymcap_cli"


class _LogHandler(RichHandler):
    def render_message(self, record: logging.LogRecord, message: str) -> ConsoleRenderable:
        try:
            return super().render_message(record, message)
        except MarkupError:
            # Exception texts and topics can contain brackets that are not markup.
            return Text(message)


def _create_handler(console: Console) -> RichHandler:
    return _LogHandler(
        console=console,
        show_time=False,
        show_path=False,
        markup=True,
        rich_tracebacks=True,
    )


class _RecordQueueHandler(QueueHandler):
    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        # The default folds tracebacks into the message, where RichHandler would parse
        # their brackets as markup.
        return record


@contextmanager
def log_through(console: Console) -> Generator[None, None, None]:
    """Write log lines through ``console`` from a background thread.

    A live display only knows about output of its own console. A line that reaches the
    terminal through ``ERR`` moves the cursor behind its back, so the next redraw erases
    the line and leaves the top of the previous display behind. The thread keeps callers
    running when the terminal stops accepting output, as on a stalled SSH connection.

    Warnings of libraries without a handler, such as the bridge client's reconnects,
    would be written directly by the caller, so they take the same path.

    Logs stay on stderr when either stream is not a terminal.
    """
    logger = logging.getLogger(_PACKAGE_LOGGER)
    original = [
        handler
        for handler in logger.handlers
        if isinstance(handler, RichHandler) and handler.console is ERR
    ]
    if not original or not ERR.is_terminal or not console.is_terminal:
        yield
        return

    queue: SimpleQueue[logging.LogRecord] = SimpleQueue()
    queue_handler = _RecordQueueHandler(queue)
    listener = QueueListener(queue, _create_handler(console))
    for handler in original:
        logger.removeHandler(handler)
    logger.addHandler(queue_handler)
    root = logging.getLogger()
    if not root.handlers:
        root.addHandler(queue_handler)
    listener.start()
    try:
        yield
    finally:
        root.removeHandler(queue_handler)
        logger.removeHandler(queue_handler)
        for handler in original:
            logger.addHandler(handler)
        listener.stop()


def setup_logging(verbose: int = 0, quiet: int = 0) -> None:
    """Configure the ``pymcap_cli`` package logger with a Rich stderr handler.

    Level mapping (``quiet`` wins if both are non-zero):

    - default -> ``INFO``
    - ``verbose >= 1`` -> ``DEBUG``
    - ``quiet == 1`` -> ``WARNING``
    - ``quiet >= 2`` -> ``ERROR``
    """
    if quiet >= 2:
        level = logging.ERROR
    elif quiet == 1:
        level = logging.WARNING
    elif verbose >= 1:
        level = logging.DEBUG
    else:
        level = logging.INFO

    logger = logging.getLogger(_PACKAGE_LOGGER)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    logger.addHandler(_create_handler(ERR))
    logger.setLevel(level)
    logger.propagate = False
