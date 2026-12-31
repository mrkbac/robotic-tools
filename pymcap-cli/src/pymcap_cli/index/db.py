"""Sidecar index database — connection factory + session helpers.

Schema lives in :mod:`pymcap_cli.index.migrations` (one numbered file per
version). The schema is append-only — no row is ever updated except for
``scan_session.finished_at`` and ``file_observation.is_deleted`` tombstones.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from platformdirs import user_cache_dir

from pymcap_cli.index.migrations import _discover, apply_pending

if TYPE_CHECKING:
    from collections.abc import Generator

SQLITE_MAX_INT = 2**63 - 1
CURRENT_SCHEMA_VERSION = max((v for v, _, _ in _discover()), default=0)

# Migration 0007 creates STRICT tables; SQLite 3.37 (2021-11-27) is the first
# release that supports them. Guard at ``connect()`` rather than module load
# because ``index_cmd`` imports this module during CLI startup, and a stray
# ``RuntimeError`` would take out unrelated commands.
_MIN_SQLITE_VERSION = (3, 37, 0)
_LOCK_TIMEOUT_S = 30.0


class IndexDbVersionError(RuntimeError):
    """Raised for a database from a newer pymcap-cli, or read-only for one that needs migrating."""

    def __init__(self, db_path: Path, current_version: int, expected_version: int) -> None:
        self.db_path = db_path
        self.current_version = current_version
        self.expected_version = expected_version
        hint = (
            "it is from a newer pymcap-cli: update pymcap-cli or use another --db"
            if current_version > expected_version
            else f"run `pymcap-cli index migrate --db {db_path}`"
        )
        super().__init__(
            f"index DB at {db_path} is schema v{current_version}, "
            f"this pymcap-cli expects v{expected_version}; {hint}"
        )


def default_db_path() -> Path:
    """Return the default sidecar DB path under the user cache directory."""
    return Path(user_cache_dir("pymcap-cli")) / "index.sqlite"


def connect(db_path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open the sidecar DB, creating parent directories and applying migrations.

    Returns a connection with WAL mode and foreign keys enabled. Caller closes.
    """
    if sqlite3.sqlite_version_info < _MIN_SQLITE_VERSION:
        required = ".".join(str(part) for part in _MIN_SQLITE_VERSION)
        raise RuntimeError(
            f"pymcap-cli index requires SQLite >= {required}; got {sqlite3.sqlite_version}"
        )
    if not read_only:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            _refuse_newer(db_path, _schema_version(db_path))
        conn = sqlite3.connect(db_path, isolation_level=None, timeout=_LOCK_TIMEOUT_S)
        _enable_wal(conn)
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        apply_pending(conn)
        return conn

    if not db_path.exists():
        raise FileNotFoundError(db_path)
    on_disk_version = _schema_version(db_path)
    _refuse_newer(db_path, on_disk_version)
    if on_disk_version < CURRENT_SCHEMA_VERSION:
        raise IndexDbVersionError(db_path, on_disk_version, CURRENT_SCHEMA_VERSION)
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    # Read-side tuning. SQLite's defaults (2 MiB page cache, no mmap) are
    # tiny relative to a sidecar catalog that is typically 100-500 MiB and
    # gets aggregated repeatedly. ``query_only`` guards against accidental
    # writer calls on a connection meant for reads.
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-65536")
    conn.execute("PRAGMA mmap_size=268435456")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Switch to WAL; SQLite doesn't wait for other processes here, unlike everywhere else."""
    deadline = time.monotonic() + _LOCK_TIMEOUT_S
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.02)
        else:
            return


def _refuse_newer(db_path: Path, version: int) -> None:
    if version > CURRENT_SCHEMA_VERSION:
        raise IndexDbVersionError(db_path, version, CURRENT_SCHEMA_VERSION)


def _schema_version(db_path: Path) -> int:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    probe = sqlite3.connect(uri, uri=True, timeout=30.0)
    try:
        return probe.execute("PRAGMA user_version").fetchone()[0]
    finally:
        probe.close()


@contextmanager
def open_db(db_path: Path, *, read_only: bool = False) -> Generator[sqlite3.Connection, None, None]:
    """Context manager wrapping :func:`connect`."""
    conn = connect(db_path, read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()


def start_session(conn: sqlite3.Connection, root_path: Path, pymcap_cli_version: str) -> int:
    """Insert a scan_session row and return its id."""
    root_file_path_id = intern_file_path(conn, str(root_path))
    cur = conn.execute(
        "INSERT INTO scan_session(started_at_ns, root_file_path_id, pymcap_cli_version) "
        "VALUES (?, ?, ?)",
        (time.time_ns(), root_file_path_id, pymcap_cli_version),
    )
    session_id = cur.lastrowid
    assert session_id is not None
    return session_id


def finish_session(conn: sqlite3.Connection, session_id: int) -> None:
    conn.execute(
        "UPDATE scan_session SET finished_at_ns = ? WHERE id = ?",
        (time.time_ns(), session_id),
    )


def intern_file_path(conn: sqlite3.Connection, value: str) -> int:
    """Return the ``file_path.id`` for ``value``, inserting the row if new."""
    conn.execute("INSERT OR IGNORE INTO file_path(value) VALUES (?)", (value,))
    row = conn.execute("SELECT id FROM file_path WHERE value = ?", (value,)).fetchone()
    return row[0]
