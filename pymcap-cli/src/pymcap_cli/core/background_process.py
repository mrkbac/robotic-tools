"""Keep a worker process out of the way of everything else on the machine."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import threading

_IDLE_PRIORITY_CLASS = 0x40


def default_background_cores() -> int:
    """Half of the cores this process may use."""
    return max(1, _usable_cores() // 2)


def _usable_cores() -> int:
    if sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def enter_background(cores: int) -> None:
    """Give this process and its children the lowest priority and at most ``cores`` cores.

    Call it first in a process started by ``multiprocessing``, before it has threads: Linux sets
    all of this per thread. Only Linux can hold child programs such as ffmpeg to the cores.
    The process ignores Ctrl-C, which its parent handles, and exits when the parent is gone.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _IDLE_PRIORITY_CLASS)
    else:
        os.nice(19)
    if sys.platform == "linux":
        usable = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, usable[-cores:])
        if ionice := shutil.which("ionice"):
            # Idle class: the disk serves everyone else first.
            subprocess.run(  # noqa: S603
                [ionice, "-c", "3", "-p", str(os.getpid())], check=False, capture_output=True
            )
    threading.Thread(target=_exit_with_parent, daemon=True).start()


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)
