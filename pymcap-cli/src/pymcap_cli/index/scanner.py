"""Recursive scanner that populates the sidecar index database.

Single writer thread (owns the SQLite connection) drains scan results from a
pool of I/O workers. Worker work per file:

  1. ``stat`` -> (size, mtime_ns, inode).
  2. Stat hit: existing ``file_observation`` row with same (path, size, mtime_ns)
     => skip without any file I/O.
  3. Error suppression: last ``scan_error`` row with matching (size, mtime_ns)
     and ``--retry-errors`` not set => skip.
  4. ``file_fingerprint`` (bounded head+tail+size byte probe).
  5. Byte-cache hit: ``file_fingerprint`` already seen with a known
     ``summary_fingerprint`` => alias to the existing content row without
     opening / rebuilding the summary.
  6. Otherwise: load the MCAP header + tail summary natively. Per-chunk
     MessageIndex reads are opt-in. Files without usable summary statistics
     are skipped unless ``rebuild_missing`` is enabled.
  7. Content hit: ``summary_fingerprint`` already in ``content`` => alias;
     otherwise insert content + child rows in one transaction.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import struct
import time
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, overload

import xxhash
from small_mcap import (
    McapError,
    RebuildInfo,
    get_header,
    get_summary,
    read_info_approximate,
    rebuild_summary,
)

from pymcap_cli.index import SANE_EPOCH_NS
from pymcap_cli.index.db import (
    SQLITE_MAX_INT,
    finish_session,
    intern_file_path,
    start_session,
)
from pymcap_cli.index.fingerprint import fingerprint_stream
from pymcap_cli.index.summary_fingerprint import compute_schema_hash_map, summary_fingerprint
from pymcap_cli.types.info_data import collect_channel_metrics
from pymcap_cli.utils import is_utf8_path

if TYPE_CHECKING:
    import sqlite3

logger = logging.getLogger(__name__)


class _SummaryUnavailableError(Exception):
    """Raised when indexing would need a full data-section rebuild."""


# Per-process state for worker pool — populated once by ``_worker_init`` in
# each child process, then read by ``_process_file_task`` for every job.
@dataclass(slots=True)
class _WorkerState:
    file_fp_cache: dict[str, str] = field(default_factory=dict)
    known_summary_fps: set[str] = field(default_factory=set)


_WORKER_STATE = _WorkerState()


def _worker_init(
    file_fp_cache: dict[str, str],
    known_summary_fps: set[str],
) -> None:
    _WORKER_STATE.file_fp_cache = file_fp_cache
    _WORKER_STATE.known_summary_fps = known_summary_fps


def _process_file_task(
    inp: _ScanInput,
    rebuild_missing: bool,
    read_message_indexes: bool,
) -> _ScanResult:
    return _process_file(
        inp,
        file_fp_cache=_WORKER_STATE.file_fp_cache,
        known_summary_fps=_WORKER_STATE.known_summary_fps,
        rebuild_missing=rebuild_missing,
        read_message_indexes=read_message_indexes,
    )


@dataclass(slots=True)
class ScanStats:
    discovered: int = 0
    dirs_walked: int = 0
    stat_skipped: int = 0
    error_skipped: int = 0
    fingerprint_reused: int = 0
    indexed: int = 0
    deleted: int = 0
    errored: int = 0
    errored_by_kind: dict[str, int] = field(default_factory=dict)


def _bump_error_kind(stats: ScanStats, kind: str) -> None:
    stats.errored_by_kind[kind] = stats.errored_by_kind.get(kind, 0) + 1


ScanProgressCallback = Callable[[ScanStats], None]


@dataclass(slots=True)
class _ScanInput:
    path: Path
    size_bytes: int
    mtime_ns: int
    inode: int


@dataclass(slots=True)
class _ChannelRow:
    channel_id: int
    topic: str
    schema_id: int
    message_encoding: str
    metadata: str | None
    message_count: int | None
    uncompressed_size_bytes: int | None
    message_start_time: int | None
    message_end_time: int | None
    distribution_blob: bytes | None


@dataclass(slots=True)
class _SchemaRow:
    schema_id: int
    name: str
    encoding: str
    schema_size: int
    schema_hash: str


@dataclass(slots=True)
class _ContentRow:
    summary_fingerprint: str
    size_bytes: int
    library: str
    profile: str
    statistics_present: bool
    message_count: int
    schema_count: int
    channel_count: int
    attachment_count: int
    metadata_count: int
    chunk_count: int
    message_start_time: int
    message_end_time: int
    # MIN/MAX over chunks whose own start clears ``SANE_EPOCH_NS``. ``None``
    # when no chunk qualifies, in which case the duration is unknown.
    sane_message_start_time: int | None
    sane_message_end_time: int | None
    # Aggregated chunk-level compression info (introduced in migration 0005).
    # ``compression`` is a comma-joined sorted set of codec names; ``""`` if
    # chunks exist but none compress; ``None`` if no chunk indexes were
    # available at all (e.g. ``scan_kind == "rebuilt"``).
    compression: str | None
    compressed_size_bytes: int | None
    uncompressed_size_bytes: int | None
    scan_kind: str
    channels: list[_ChannelRow] = field(default_factory=list)
    schemas: list[_SchemaRow] = field(default_factory=list)


@dataclass(slots=True)
class _ScanResult:
    inp: _ScanInput
    file_fingerprint: str | None = None
    summary_fingerprint: str | None = None
    content: _ContentRow | None = None
    error_kind: str | None = None
    error_message: str | None = None


_DEFAULT_WALKER_WORKERS = 8
_WALKER_PROBE_DIRECTORIES = 2
_SLOW_DIRECTORY_SCAN_NS = 250_000
_INLINE_FILE_LIMIT = 128
_INLINE_BYTE_LIMIT = 16 * 1024 * 1024


def _iter_mcap_files(
    root: Path,
    *,
    recurse: bool,
    on_dir_done: Callable[[int], None] | None = None,
    walker_workers: int | None = None,
) -> Iterator[tuple[Path, os.stat_result | None]]:
    """Yield ``(path, stat_result | None)`` for every ``.mcap`` under ``root``.

    Recursive walks start serially and switch to a small thread pool when the
    first directories are slow. On slow mounts (NFS, FUSE, SSHFS) most of the
    per-directory cost is round-trip latency rather than CPU work, so threads
    overlap those round trips. Fast local filesystems avoid the thread-pool
    overhead. An explicit ``walker_workers`` value bypasses this selection;
    values up to one use the serial walker.

    The walker hands the caller the ``stat_result`` from each entry, so the
    main loop avoids a second ``stat`` per file. ``follow_symlinks=False``
    on directory descent matches :meth:`Path.rglob`'s default and skips
    venv / cache symlinks.

    ``on_dir_done`` is called with the running directory count after every
    finished directory, so the caller can drive a progress UI even before
    the first ``.mcap`` is yielded.
    """
    if root.is_file():
        if root.suffix.lower() == ".mcap":
            yield root.resolve(), None
        return
    if not root.is_dir():
        return

    root_str = str(root.resolve())

    if not recurse:
        try:
            scan_it = os.scandir(root_str)
        except OSError:
            return
        with scan_it:
            for entry in scan_it:
                if not entry.name.lower().endswith(".mcap"):
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    yield Path(entry.path), st
        if on_dir_done is not None:
            on_dir_done(1)
        return

    if walker_workers is None:
        yield from _iter_mcap_files_adaptive(root_str, on_dir_done=on_dir_done)
    elif walker_workers <= 1:
        yield from _iter_mcap_files_serial(root_str, on_dir_done=on_dir_done)
    else:
        yield from _iter_mcap_files_parallel(
            [root_str], walker_workers=walker_workers, on_dir_done=on_dir_done
        )


def _iter_mcap_files_adaptive(
    root_str: str,
    *,
    on_dir_done: Callable[[int], None] | None,
) -> Iterator[tuple[Path, os.stat_result]]:
    stack = [root_str]
    dirs_done = 0
    elapsed_ns = 0
    while stack:
        directory = stack.pop()
        started_ns = time.perf_counter_ns()
        scanned = _scan_directory(directory)
        if scanned is None:
            continue
        new_dirs, files = scanned
        elapsed_ns += time.perf_counter_ns() - started_ns
        stack.extend(new_dirs)
        dirs_done += 1
        if on_dir_done is not None and dirs_done % 200 == 0:
            on_dir_done(dirs_done)

        should_parallelize = (
            dirs_done == _WALKER_PROBE_DIRECTORIES
            and bool(stack)
            and elapsed_ns // dirs_done >= _SLOW_DIRECTORY_SCAN_NS
        )
        yield from files
        if should_parallelize:
            if on_dir_done is not None:
                on_dir_done(dirs_done)

            def _offset_progress(
                parallel_dirs_done: int,
                serial_dirs_done: int = dirs_done,
            ) -> None:
                if on_dir_done is not None:
                    on_dir_done(serial_dirs_done + parallel_dirs_done)

            yield from _iter_mcap_files_parallel(
                stack,
                walker_workers=_DEFAULT_WALKER_WORKERS,
                on_dir_done=_offset_progress,
            )
            return

    if on_dir_done is not None:
        on_dir_done(dirs_done)


def _scan_directory(
    directory: str,
) -> tuple[list[str], list[tuple[Path, os.stat_result]]] | None:
    new_dirs: list[str] = []
    files: list[tuple[Path, os.stat_result]] = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        new_dirs.append(entry.path)
                        continue
                    if not entry.name.lower().endswith(".mcap"):
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    files.append((Path(entry.path), st))
    except OSError:
        return None
    return new_dirs, files


def _iter_mcap_files_serial(
    root_str: str,
    *,
    on_dir_done: Callable[[int], None] | None,
) -> Iterator[tuple[Path, os.stat_result]]:
    """Single-threaded BFS used when ``walker_workers <= 1``."""
    stack: list[str] = [root_str]
    dirs_done = 0
    while stack:
        directory = stack.pop()
        try:
            scan_it = os.scandir(directory)
        except OSError:
            continue
        with scan_it:
            for entry in scan_it:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                        continue
                    if not entry.name.lower().endswith(".mcap"):
                        continue
                    st = entry.stat()
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    yield Path(entry.path), st
        dirs_done += 1
        if on_dir_done is not None and dirs_done % 200 == 0:
            on_dir_done(dirs_done)
    if on_dir_done is not None:
        on_dir_done(dirs_done)


def _iter_mcap_files_parallel(
    root_strs: list[str],
    *,
    walker_workers: int,
    on_dir_done: Callable[[int], None] | None,
) -> Iterator[tuple[Path, os.stat_result]]:
    """Walk the tree with a small thread pool issuing scandir() in parallel.

    Each future returns one directory's subdirectories and files as a batch.
    The caller schedules the next directory futures before yielding the files,
    keeping slow mounts busy without a per-file cross-thread queue.
    """

    dirs_done = 0
    with ThreadPoolExecutor(max_workers=walker_workers) as executor:
        pending = {executor.submit(_scan_directory, root_str) for root_str in root_strs}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                scanned = future.result()
                new_dirs, files = scanned if scanned is not None else ([], [])
                dirs_done += 1
                pending.update(executor.submit(_scan_directory, path) for path in new_dirs)
                yield from files
                if on_dir_done is not None and dirs_done % 200 == 0:
                    on_dir_done(dirs_done)
    if on_dir_done is not None:
        on_dir_done(dirs_done)


def _error_skip(
    conn: sqlite3.Connection,
    inp: _ScanInput,
    *,
    rebuild_missing: bool,
) -> bool:
    row = conn.execute(
        """SELECT se.error_kind FROM scan_error se
           JOIN file_path fp ON fp.id = se.file_path_id
           WHERE fp.value = ? AND se.size_bytes = ? AND se.mtime_ns = ?
           ORDER BY se.id DESC LIMIT 1""",
        (str(inp.path), inp.size_bytes, inp.mtime_ns),
    ).fetchone()
    if row is None:
        return False
    return not (rebuild_missing and row[0] == "no_summary")


def _content_exists(conn: sqlite3.Connection, summary_fp: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM content WHERE summary_fingerprint=? LIMIT 1",
        (summary_fp,),
    ).fetchone()
    return row is not None


def _current_files_for_root(
    conn: sqlite3.Connection,
    root: Path,
    *,
    recurse: bool,
) -> dict[str, tuple[int, int, int | None]]:
    root = root.resolve()
    if root.is_file():
        rows = conn.execute(
            "SELECT abs_path, size_bytes, mtime_ns, content_id "
            "FROM current_file WHERE abs_path = ?",
            (str(root),),
        ).fetchall()
        return {row[0]: (row[1], row[2], row[3]) for row in rows}

    root_str = str(root)
    child_prefix = root_str if root_str.endswith(os.sep) else f"{root_str}{os.sep}"
    child_upper = child_prefix[:-1] + chr(ord(child_prefix[-1]) + 1)
    rows = conn.execute(
        "SELECT abs_path, size_bytes, mtime_ns, content_id FROM current_file "
        "WHERE abs_path = ? OR (abs_path >= ? AND abs_path < ?)",
        (root_str, child_prefix, child_upper),
    ).fetchall()
    files = {row[0]: (row[1], row[2], row[3]) for row in rows}
    if recurse:
        return files
    return {path: values for path, values in files.items() if Path(path).parent == root}


def _load_summary_info(
    f: IO[bytes],
    *,
    rebuild_missing: bool,
    read_message_indexes: bool,
) -> tuple[RebuildInfo, str]:
    """Return (info, scan_kind). ``info.summary.statistics`` is guaranteed non-None.

    The default fast path reads only the native header and tail summary. The
    caller can opt into :func:`small_mcap.read_info_approximate`, which also
    reads per-chunk MessageIndex records by random-access seek for approximate
    per-channel sizes and timestamps. Falls through to a full data-section
    rebuild only when the caller opts in with ``rebuild_missing``.
    """
    # Probe the header first. A missing / malformed MCAP header is a
    # "corrupt" classification — letting ``McapError`` propagate keeps the
    # outer error mapping in ``_process_file`` honest. After this we treat
    # exceptions from the summary / MessageIndex reads as "no usable summary"
    # rather than "corrupt".
    f.seek(0)
    header = get_header(f)
    summary_has_no_statistics = False

    if read_message_indexes:
        f.seek(0)
        try:
            info = read_info_approximate(f)
        except (McapError, AssertionError):
            info = None

        if info is not None and info.summary.statistics is not None:
            return info, "summary"
        summary_has_no_statistics = info is not None and info.summary.statistics is None
    else:
        try:
            summary = get_summary(f)
        except (McapError, AssertionError):
            summary = None

        if summary is not None and summary.statistics is not None:
            return RebuildInfo(header=header, summary=summary), "summary"
        summary_has_no_statistics = summary is not None and summary.statistics is None

    if not rebuild_missing:
        if summary_has_no_statistics:
            raise _SummaryUnavailableError("MCAP summary is missing Statistics")
        raise _SummaryUnavailableError("MCAP has no readable summary section")

    f.seek(0)
    result = rebuild_summary(
        f,
        validate_crc=False,
        calculate_channel_sizes=True,
        exact_sizes=False,
    )
    return result, "rebuilt"


_DISTRIBUTION_HEADER_STRUCT = struct.Struct("<H")


def _pack_distribution_counts(counts: list[int]) -> bytes:
    for count in counts:
        if count < 0 or count > 0xFFFFFFFF:
            raise ValueError("distribution bin count does not fit uint32")
    raw = _DISTRIBUTION_HEADER_STRUCT.pack(len(counts))
    if counts:
        raw += struct.pack(f"<{len(counts)}I", *counts)
    return zlib.compress(raw, 6)


def unpack_distribution_blob(blob: bytes | None) -> list[int] | None:
    """Unpack a zlib-compressed per-channel activity histogram."""
    if not blob:
        return None
    raw = zlib.decompress(blob)
    if len(raw) < _DISTRIBUTION_HEADER_STRUCT.size:
        raise ValueError("distribution blob is missing its header")
    (bucket_count,) = _DISTRIBUTION_HEADER_STRUCT.unpack(raw[: _DISTRIBUTION_HEADER_STRUCT.size])
    body = raw[_DISTRIBUTION_HEADER_STRUCT.size :]
    expected_body_size = bucket_count * 4
    if len(body) != expected_body_size:
        raise ValueError("distribution blob length does not match its header")
    if bucket_count == 0:
        return []
    return list(struct.unpack(f"<{bucket_count}I", body))


@overload
def _limit_time(timestamp_ns: int) -> int: ...
@overload
def _limit_time(timestamp_ns: int | None) -> int | None: ...
def _limit_time(timestamp_ns: int | None) -> int | None:
    """SQLite has no room for times after 2262, such as -1 written as unsigned."""
    return None if timestamp_ns is None else min(timestamp_ns, SQLITE_MAX_INT)


def _check_range(content: _ContentRow) -> None:
    """Reject numbers that SQLite can't store and only a damaged summary has."""
    numbers = [
        content.message_count,
        content.compressed_size_bytes,
        content.uncompressed_size_bytes,
        *(channel.message_count for channel in content.channels),
        *(channel.uncompressed_size_bytes for channel in content.channels),
    ]
    if any(number is not None and number > SQLITE_MAX_INT for number in numbers):
        raise McapError("MCAP summary has a count or size that is out of range")


def _build_content_row(
    summary_fp: str,
    info: RebuildInfo,
    size_bytes: int,
    scan_kind: str,
    schema_hash_by_id: dict[int, str],
) -> _ContentRow:
    header = info.header
    summary = info.summary
    stats = summary.statistics
    channel_message_counts = stats.channel_message_counts if stats is not None else {}
    channel_sizes = info.channel_sizes or {}
    file_start = stats.message_start_time if stats is not None else 0
    file_end = stats.message_end_time if stats is not None else 0
    metrics = collect_channel_metrics(info, file_start, max(file_end - file_start, 0))

    channels = [
        _ChannelRow(
            channel_id=ch.id,
            topic=ch.topic,
            schema_id=ch.schema_id,
            message_encoding=ch.message_encoding,
            metadata=json.dumps(ch.metadata) if ch.metadata else None,
            message_count=channel_message_counts.get(ch.id),
            uncompressed_size_bytes=channel_sizes.get(ch.id),
            message_start_time=_limit_time(metrics.message_start_time.get(ch.id)),
            message_end_time=_limit_time(metrics.message_end_time.get(ch.id)),
            distribution_blob=(
                _pack_distribution_counts(distribution)
                if (distribution := metrics.per_channel_distributions.get(ch.id)) is not None
                else None
            ),
        )
        for ch in summary.channels.values()
    ]

    schemas = [
        _SchemaRow(
            schema_id=sc.id,
            name=sc.name,
            encoding=sc.encoding,
            schema_size=len(sc.data),
            schema_hash=schema_hash_by_id[sc.id],
        )
        for sc in summary.schemas.values()
    ]

    sane_starts = [
        ci.message_start_time
        for ci in summary.chunk_indexes
        if ci.message_start_time >= SANE_EPOCH_NS
    ]
    sane_ends = [
        ci.message_end_time
        for ci in summary.chunk_indexes
        if ci.message_start_time >= SANE_EPOCH_NS
    ]

    # Compression aggregates. ``None`` (rather than ``0`` / ``""``) when no
    # chunk indexes are available, so readers can tell "unknown" from
    # "definitely uncompressed". Per-chunk ``compression`` is a string; the
    # MCAP spec uses ``""`` for uncompressed chunks. We map that to the
    # explicit token ``"none"`` so a mixed file (some zstd + some
    # uncompressed chunks) round-trips as ``"none,zstd"`` instead of
    # silently looking like a pure-zstd file.
    if summary.chunk_indexes:
        codecs = sorted({(ci.compression or "none") for ci in summary.chunk_indexes})
        compression: str | None = ",".join(codecs)
        compressed_size_bytes: int | None = sum(
            ci.compressed_size or 0 for ci in summary.chunk_indexes
        )
        uncompressed_size_bytes: int | None = sum(
            ci.uncompressed_size or 0 for ci in summary.chunk_indexes
        )
    else:
        compression = None
        compressed_size_bytes = None
        uncompressed_size_bytes = None

    return _ContentRow(
        summary_fingerprint=summary_fp,
        size_bytes=size_bytes,
        library=header.library,
        profile=header.profile,
        statistics_present=stats is not None,
        message_count=(stats.message_count if stats is not None else 0),
        schema_count=(stats.schema_count if stats is not None else len(summary.schemas)),
        channel_count=(stats.channel_count if stats is not None else len(summary.channels)),
        attachment_count=(stats.attachment_count if stats is not None else 0),
        metadata_count=(stats.metadata_count if stats is not None else 0),
        chunk_count=(stats.chunk_count if stats is not None else len(summary.chunk_indexes)),
        message_start_time=_limit_time(stats.message_start_time if stats is not None else 0),
        message_end_time=_limit_time(stats.message_end_time if stats is not None else 0),
        sane_message_start_time=_limit_time(min(sane_starts, default=None)),
        sane_message_end_time=_limit_time(max(sane_ends, default=None)),
        compression=compression,
        compressed_size_bytes=compressed_size_bytes,
        uncompressed_size_bytes=uncompressed_size_bytes,
        scan_kind=scan_kind,
        channels=channels,
        schemas=schemas,
    )


def _process_file(
    inp: _ScanInput,
    *,
    file_fp_cache: dict[str, str],
    known_summary_fps: set[str],
    rebuild_missing: bool,
    read_message_indexes: bool,
) -> _ScanResult:
    """Worker step. Computes file_fingerprint, then either reuses the cached
    summary_fingerprint (byte-cache hit) or loads/rebuilds the summary and
    computes a new summary_fingerprint.
    """
    file_fp: str | None = None
    try:
        with inp.path.open("rb") as f:
            file_fp = fingerprint_stream(f, inp.size_bytes)
        cached_summary_fp = file_fp_cache.get(file_fp)
        if cached_summary_fp is not None:
            return _ScanResult(
                inp=inp,
                file_fingerprint=file_fp,
                summary_fingerprint=cached_summary_fp,
            )

        with inp.path.open("rb") as f:
            info, scan_kind = _load_summary_info(
                f,
                rebuild_missing=rebuild_missing,
                read_message_indexes=read_message_indexes,
            )
        schema_hash_by_id = compute_schema_hash_map(info.summary)
        summary_fp = summary_fingerprint(info, schema_hash_by_id=schema_hash_by_id)

        if summary_fp in known_summary_fps:
            # Same logical content as another file we've already inserted —
            # no need to build a full content row.
            return _ScanResult(
                inp=inp,
                file_fingerprint=file_fp,
                summary_fingerprint=summary_fp,
            )

        content = _build_content_row(summary_fp, info, inp.size_bytes, scan_kind, schema_hash_by_id)
        _check_range(content)
        if SQLITE_MAX_INT in (content.message_start_time, content.message_end_time):
            logger.warning("Has a time after 2262, which the index can't hold: %s", inp.path)
        return _ScanResult(
            inp=inp,
            file_fingerprint=file_fp,
            summary_fingerprint=summary_fp,
            content=content,
        )
    except OSError as exc:
        return _ScanResult(
            inp=inp,
            file_fingerprint=file_fp,
            error_kind="io",
            error_message=str(exc),
        )
    except _SummaryUnavailableError as exc:
        return _ScanResult(
            inp=inp,
            file_fingerprint=file_fp,
            error_kind="no_summary",
            error_message=str(exc),
        )
    except McapError as exc:
        return _ScanResult(
            inp=inp,
            file_fingerprint=file_fp,
            error_kind="corrupt",
            error_message=str(exc),
        )
    except Exception as exc:  # noqa: BLE001 - damaged bytes raise anything, such as struct.error
        return _ScanResult(
            inp=inp,
            file_fingerprint=file_fp,
            error_kind="corrupt",
            error_message=f"{type(exc).__name__}: {exc}",
        )


def _current_content_id(conn: sqlite3.Connection, file_path_id: int) -> int | None:
    """The content of a path now, which another process may have changed since the scan began."""
    row = conn.execute(
        "SELECT content_id FROM file_observation WHERE file_path_id = ? ORDER BY id DESC LIMIT 1",
        (file_path_id,),
    ).fetchone()
    return None if row is None else row[0]


def _record_observation(
    conn: sqlite3.Connection,
    inp: _ScanInput,
    file_fp: str,
    content_id: int | None,
    session_id: int,
) -> None:
    file_path_id = intern_file_path(conn, str(inp.path))
    previous_content_id = _current_content_id(conn, file_path_id)
    conn.execute(
        """INSERT INTO file_observation
           (file_path_id, size_bytes, mtime_ns, inode, file_fingerprint,
            content_id, scan_session_id, observed_at_ns)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            file_path_id,
            inp.size_bytes,
            inp.mtime_ns,
            inp.inode if inp.inode <= SQLITE_MAX_INT else None,  # such as from mergerfs
            file_fp,
            content_id,
            session_id,
            time.time_ns(),
        ),
    )
    _update_content_current_file_count(conn, previous_content_id, content_id)


def _increment_content_current_file_count(
    conn: sqlite3.Connection,
    content_id: int | None,
) -> None:
    if content_id is None:
        return
    conn.execute(
        "INSERT INTO content_current_file_count(content_id, file_count) "
        "VALUES (?, 1) "
        "ON CONFLICT(content_id) DO UPDATE SET file_count = file_count + 1",
        (content_id,),
    )


def _decrement_content_current_file_count(
    conn: sqlite3.Connection,
    content_id: int | None,
) -> None:
    if content_id is None:
        return
    conn.execute(
        "DELETE FROM content_current_file_count WHERE content_id = ? AND file_count <= 1",
        (content_id,),
    )
    conn.execute(
        "UPDATE content_current_file_count "
        "SET file_count = file_count - 1 "
        "WHERE content_id = ? AND file_count > 1",
        (content_id,),
    )


def _update_content_current_file_count(
    conn: sqlite3.Connection,
    previous_content_id: int | None,
    content_id: int | None,
) -> None:
    if previous_content_id == content_id:
        return
    _decrement_content_current_file_count(conn, previous_content_id)
    _increment_content_current_file_count(conn, content_id)


def _record_error(
    conn: sqlite3.Connection,
    inp: _ScanInput,
    kind: str,
    message: str,
    session_id: int,
) -> None:
    file_path_id = intern_file_path(conn, str(inp.path))
    conn.execute(
        """INSERT INTO scan_error
           (file_path_id, size_bytes, mtime_ns, scan_session_id, observed_at_ns,
            error_kind, error_message)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            file_path_id,
            inp.size_bytes,
            inp.mtime_ns,
            session_id,
            time.time_ns(),
            kind,
            message,
        ),
    )


def _record_deletion(
    conn: sqlite3.Connection,
    abs_path: str,
    session_id: int,
) -> None:
    file_path_id = intern_file_path(conn, abs_path)
    previous_content_id = _current_content_id(conn, file_path_id)
    conn.execute(
        """INSERT INTO file_observation
           (file_path_id, size_bytes, mtime_ns, inode, file_fingerprint,
            content_id, is_deleted, scan_session_id, observed_at_ns)
           VALUES (?, 0, 0, NULL, '', NULL, 1, ?, ?)""",
        (file_path_id, session_id, time.time_ns()),
    )
    _update_content_current_file_count(conn, previous_content_id, None)


def _insert_content(
    conn: sqlite3.Connection,
    content: _ContentRow,
    session_id: int,
    *,
    topic_id_cache: dict[str, int],
    schema_pk_id_cache: dict[str, int],
    channel_sig_cache: dict[tuple[int, int, str, int], int],
    metadata_id_cache: dict[str, int],
    library_id_cache: dict[str, int],
    profile_id_cache: dict[str, int],
) -> int:
    """Insert ``content`` + child rows. Returns the new ``content_id``.

    Mutates the caches so repeated topic / schema / channel-signature /
    library / profile lookups within one scan don't re-roundtrip to SQLite.
    """
    library_id = _intern_simple_dim(conn, "library", "name", content.library, library_id_cache)
    profile_id = _intern_simple_dim(conn, "profile", "name", content.profile, profile_id_cache)
    cur = conn.execute(
        """INSERT INTO content
           (summary_fingerprint, size_bytes, library_id, profile_id, message_count, schema_count,
            channel_count, attachment_count, metadata_count, chunk_count,
            message_start_time_ns, message_end_time_ns,
            sane_message_start_time_ns, sane_message_end_time_ns,
            compression, compressed_size_bytes, uncompressed_size_bytes,
            scan_kind, first_seen_at_ns, first_seen_scan_session_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            content.summary_fingerprint,
            content.size_bytes,
            library_id,
            profile_id,
            content.message_count,
            content.schema_count,
            content.channel_count,
            content.attachment_count,
            content.metadata_count,
            content.chunk_count,
            content.message_start_time,
            content.message_end_time,
            content.sane_message_start_time,
            content.sane_message_end_time,
            content.compression,
            content.compressed_size_bytes,
            content.uncompressed_size_bytes,
            content.scan_kind,
            time.time_ns(),
            session_id,
        ),
    )
    content_id = cur.lastrowid
    assert content_id is not None

    # ``schema`` dimension table — one row per canonical schema hash.
    for sc in content.schemas:
        sh = sc.schema_hash
        if sh in schema_pk_id_cache:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO schema(schema_hash, name, encoding, size_bytes) "
            "VALUES (?, ?, ?, ?)",
            (sh, sc.name, sc.encoding, sc.schema_size),
        )
        row = conn.execute("SELECT id FROM schema WHERE schema_hash = ?", (sh,)).fetchone()
        schema_pk_id_cache[sh] = row[0]

    # Map file-local schema_id → canonical schema.id (NULL when the
    # channel declares no schema, i.e. schema_id == 0 in MCAP).
    schema_id_by_local: dict[int, int | None] = {
        sc.schema_id: schema_pk_id_cache[sc.schema_hash] for sc in content.schemas
    }

    # ``topic`` dimension table — one row per channel topic string.
    for ch in content.channels:
        topic = ch.topic
        if topic in topic_id_cache:
            continue
        conn.execute("INSERT OR IGNORE INTO topic(name) VALUES (?)", (topic,))
        row = conn.execute("SELECT id FROM topic WHERE name = ?", (topic,)).fetchone()
        topic_id_cache[topic] = row[0]

    # ``channel_metadata`` dim — same JSON metadata repeats heavily across
    # files. Intern + zlib-compress so the channel_signature row carries only
    # an INTEGER FK.
    def _intern_channel_metadata(raw: str | None) -> int | None:
        if raw is None:
            return None
        cached = metadata_id_cache.get(raw)
        if cached is not None:
            return cached
        encoded = raw.encode("utf-8")
        content_hash = xxhash.xxh3_128_hexdigest(encoded)
        conn.execute(
            "INSERT OR IGNORE INTO channel_metadata(content_hash, metadata_json_zlib) "
            "VALUES (?, ?)",
            (content_hash, zlib.compress(encoded, 6)),
        )
        row = conn.execute(
            "SELECT id FROM channel_metadata WHERE content_hash = ?",
            (content_hash,),
        ).fetchone()
        metadata_id_cache[raw] = row[0]
        return row[0]

    # ``channel_signature`` dimension — collapses the
    # (topic, schema, encoding, metadata) tuple that repeats heavily across
    # files. Keyed by the small INTEGER ``channel_metadata.id`` rather than
    # the raw blob.
    channel_rows: list[
        tuple[int, int, int, int | None, int | None, int | None, int | None, bytes | None]
    ] = []
    for ch in content.channels:
        topic_id = topic_id_cache[ch.topic]
        schema_id = schema_id_by_local.get(ch.schema_id)
        encoding = ch.message_encoding
        metadata_id = _intern_channel_metadata(ch.metadata)
        sig_key = (
            topic_id,
            schema_id if schema_id is not None else 0,
            encoding or "",
            metadata_id if metadata_id is not None else 0,
        )
        sig_id = channel_sig_cache.get(sig_key)
        if sig_id is None:
            conn.execute(
                "INSERT OR IGNORE INTO channel_signature"
                " (topic_id, schema_id, message_encoding, channel_metadata_id)"
                " VALUES (?, ?, ?, ?)",
                (topic_id, schema_id, encoding, metadata_id),
            )
            row = conn.execute(
                "SELECT id FROM channel_signature"
                " WHERE topic_id = ?"
                "   AND COALESCE(schema_id, 0) = ?"
                "   AND COALESCE(message_encoding, '') = ?"
                "   AND COALESCE(channel_metadata_id, 0) = ?",
                sig_key,
            ).fetchone()
            sig_id = row[0]
            channel_sig_cache[sig_key] = sig_id
        channel_rows.append(
            (
                content_id,
                ch.channel_id,
                sig_id,
                ch.message_count,
                ch.uncompressed_size_bytes,
                ch.message_start_time,
                ch.message_end_time,
                ch.distribution_blob,
            )
        )

    conn.executemany(
        """INSERT INTO content_channel
           (content_id, mcap_channel_id, channel_signature_id, message_count,
            uncompressed_size_bytes,
            message_start_time_ns, message_end_time_ns,
            distribution_blob)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        channel_rows,
    )
    conn.executemany(
        """INSERT INTO content_schema
           (content_id, mcap_schema_id, schema_id)
           VALUES (?, ?, ?)""",
        [(content_id, sc.schema_id, schema_pk_id_cache[sc.schema_hash]) for sc in content.schemas],
    )
    return content_id


def _intern_simple_dim(
    conn: sqlite3.Connection,
    table: str,
    column: str,
    value: str | None,
    cache: dict[str, int],
) -> int | None:
    """Return the dim row id for ``value`` (NULL → NULL), populating if new.

    Used for the two-column ``(id, <column>)`` dims with a UNIQUE on ``<column>``:
    ``library`` and ``profile``.
    """
    if value is None:
        return None
    cached = cache.get(value)
    if cached is not None:
        return cached
    conn.execute(f"INSERT OR IGNORE INTO {table}({column}) VALUES (?)", (value,))  # noqa: S608
    row = conn.execute(f"SELECT id FROM {table} WHERE {column} = ?", (value,)).fetchone()  # noqa: S608
    cache[value] = row[0]
    return row[0]


def _update_content_aggregates(
    conn: sqlite3.Connection,
    content_id: int,
    content: _ContentRow,
    *,
    update_channel_metrics: bool,
) -> None:
    """Refresh the *derived* columns on an existing ``content`` row.

    Used by ``scan(..., force_rebuild=True)`` to backfill columns that landed
    in a later migration (e.g. ``compression`` / ``compressed_size_bytes`` /
    ``uncompressed_size_bytes`` from 0005, per-channel size, time range, and
    distribution from 0006) on rows that were inserted before those columns
    existed and therefore still hold ``NULL``.

    Counts / fingerprints / channel_sig membership are deliberately NOT
    updated — a file whose byte content changed would land on a different
    ``summary_fingerprint`` and become a new ``content`` row instead of
    overwriting this one. Per-channel aggregates ARE refreshed in place on
    the existing ``(content_id, channel_id)`` rows only when the current scan
    actually read or rebuilt per-channel metrics.
    """
    conn.execute(
        "UPDATE content "
        "   SET sane_message_start_time_ns = ?, "
        "       sane_message_end_time_ns   = ?, "
        "       compression                = ?, "
        "       compressed_size_bytes      = ?, "
        "       uncompressed_size_bytes    = ? "
        " WHERE id = ?",
        (
            content.sane_message_start_time,
            content.sane_message_end_time,
            content.compression,
            content.compressed_size_bytes,
            content.uncompressed_size_bytes,
            content_id,
        ),
    )
    if update_channel_metrics:
        conn.executemany(
            "UPDATE content_channel "
            "   SET uncompressed_size_bytes = ?, "
            "       message_start_time_ns   = ?, "
            "       message_end_time_ns     = ?, "
            "       distribution_blob       = ? "
            " WHERE content_id = ? AND mcap_channel_id = ?",
            [
                (
                    ch.uncompressed_size_bytes,
                    ch.message_start_time,
                    ch.message_end_time,
                    ch.distribution_blob,
                    content_id,
                    ch.channel_id,
                )
                for ch in content.channels
            ],
        )


def _content_has_channel_metrics(content: _ContentRow) -> bool:
    return any(
        ch.uncompressed_size_bytes is not None
        or ch.message_start_time is not None
        or ch.message_end_time is not None
        or ch.distribution_blob is not None
        for ch in content.channels
    )


def _existing_summary_fingerprints(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT summary_fingerprint FROM content")}


def _existing_file_to_summary(conn: sqlite3.Connection) -> dict[str, str]:
    """Map file_fingerprint → summary_fingerprint from prior scans.

    Used to short-circuit the rebuild step when a file with the same bounded
    byte probe is encountered again under a new path.
    """
    return {
        row[0]: row[1]
        for row in conn.execute(
            "SELECT DISTINCT obs.file_fingerprint, c.summary_fingerprint "
            "FROM file_observation obs "
            "JOIN content c ON c.id = obs.content_id "
            "WHERE obs.content_id IS NOT NULL"
        )
    }


def scan(
    root: Path,
    conn: sqlite3.Connection,
    *,
    pymcap_cli_version: str,
    jobs: int = 8,
    recurse: bool = True,
    retry_errors: bool = False,
    rebuild_missing: bool = False,
    read_message_indexes: bool = False,
    force_rebuild: bool = False,
    settle_s: float = 0,
    is_rescan: bool = False,
    progress: ScanProgressCallback | None = None,
) -> ScanStats:
    """Scan ``root`` and update ``conn``.

    The connection is used exclusively by this function; do not share it with
    concurrent writers.

    ``force_rebuild=True`` bypasses every short-circuit so each file is
    re-read and the catalog's per-content aggregates (compression, sane
    times, etc.) get refreshed in place. Per-channel metrics are refreshed
    only when this scan reads MessageIndex records or rebuilds a missing
    summary.

    Files changed within the last ``settle_s`` seconds are left for a later
    scan: they are probably still being written. ``is_rescan=True`` is for
    frequent scans: one that finds no change leaves no session behind.
    """
    stats = ScanStats()
    current_files = _current_files_for_root(conn, root, recurse=recurse)
    current_paths = set(current_files)
    session_id: int | None = None

    def _ensure_session() -> int:
        nonlocal session_id
        if session_id is None:
            session_id = start_session(conn, root, pymcap_cli_version)
        return session_id

    # Per-scan caches.
    content_id_by_fp: dict[str, int] = {}
    topic_id_cache: dict[str, int] = {}
    schema_pk_id_cache: dict[str, int] = {}
    channel_sig_cache: dict[tuple[int, int, str, int], int] = {}
    metadata_id_cache: dict[str, int] = {}
    library_id_cache: dict[str, int] = {}
    profile_id_cache: dict[str, int] = {}
    known_summary_fps: set[str] = set()
    file_fp_cache: dict[str, str] = {}

    def _resolve_content_id(summary_fp: str) -> int:
        cid = content_id_by_fp.get(summary_fp)
        if cid is not None:
            return cid
        row = conn.execute(
            "SELECT id FROM content WHERE summary_fingerprint = ?",
            (summary_fp,),
        ).fetchone()
        assert row is not None, f"content row missing for {summary_fp!r}"
        content_id_by_fp[summary_fp] = row[0]
        return row[0]

    def _record_scan_error(inp: _ScanInput, kind: str, message: str, file_fp: str = "") -> None:
        active_session_id = _ensure_session()
        conn.execute("BEGIN IMMEDIATE")
        try:
            _record_error(conn, inp, kind, message, active_session_id)
            _record_observation(
                conn,
                inp,
                file_fp,
                None,
                active_session_id,
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def _record_scan_result(result: _ScanResult) -> None:
        """Apply one scan result. Caller wraps a batch in a single BEGIN/COMMIT."""
        active_session_id = _ensure_session()
        if result.error_kind is not None:
            _record_error(
                conn,
                result.inp,
                result.error_kind,
                result.error_message or "",
                active_session_id,
            )
            _record_observation(
                conn,
                result.inp,
                result.file_fingerprint or "",
                None,
                active_session_id,
            )
            stats.errored += 1
            _bump_error_kind(stats, result.error_kind)
        elif result.summary_fingerprint is not None and result.content is None:
            content_id = _resolve_content_id(result.summary_fingerprint)
            _record_observation(
                conn,
                result.inp,
                result.file_fingerprint or "",
                content_id,
                active_session_id,
            )
            file_fp_cache[result.file_fingerprint or ""] = result.summary_fingerprint
            stats.fingerprint_reused += 1
        elif result.summary_fingerprint is not None and result.content is not None:
            if _content_exists(conn, result.summary_fingerprint):
                content_id = _resolve_content_id(result.summary_fingerprint)
                if force_rebuild:
                    # Refresh the columns that get computed at scan time
                    # (post-0005 added compression aggregates; existing rows
                    # may have NULLs that we want to fill in).
                    _update_content_aggregates(
                        conn,
                        content_id,
                        result.content,
                        update_channel_metrics=_content_has_channel_metrics(result.content),
                    )
                _record_observation(
                    conn,
                    result.inp,
                    result.file_fingerprint or "",
                    content_id,
                    active_session_id,
                )
                stats.fingerprint_reused += 1
            else:
                content_id = _insert_content(
                    conn,
                    result.content,
                    active_session_id,
                    topic_id_cache=topic_id_cache,
                    schema_pk_id_cache=schema_pk_id_cache,
                    channel_sig_cache=channel_sig_cache,
                    metadata_id_cache=metadata_id_cache,
                    library_id_cache=library_id_cache,
                    profile_id_cache=profile_id_cache,
                )
                content_id_by_fp[result.summary_fingerprint] = content_id
                _record_observation(
                    conn,
                    result.inp,
                    result.file_fingerprint or "",
                    content_id,
                    active_session_id,
                )
                known_summary_fps.add(result.summary_fingerprint)
                stats.indexed += 1
            file_fp_cache[result.file_fingerprint or ""] = result.summary_fingerprint

        if progress is not None:
            progress(stats)

    try:
        max_workers = max(1, jobs)
        max_pending = max_workers * 4
        pending: set[Future[_ScanResult]] = set()
        pool: ProcessPoolExecutor | None = None
        caches_loaded = False
        buffered_inputs: list[_ScanInput] = []
        buffered_bytes = 0
        can_inline = not force_rebuild and (
            max_workers == 1 or bool(current_files) or root.is_file()
        )

        def _ensure_caches() -> None:
            nonlocal caches_loaded
            if caches_loaded:
                return
            if not force_rebuild:
                file_fp_cache.update(_existing_file_to_summary(conn))
                known_summary_fps.update(_existing_summary_fingerprints(conn))
            caches_loaded = True

        def _ensure_pool() -> ProcessPoolExecutor:
            nonlocal pool
            if pool is not None:
                return pool
            _ensure_caches()
            if force_rebuild:
                file_fp_cache_snapshot: dict[str, str] = {}
                known_summary_fps_snapshot: set[str] = set()
            else:
                file_fp_cache_snapshot = dict(file_fp_cache)
                known_summary_fps_snapshot = set(known_summary_fps)
            pool = ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=_worker_init,
                initargs=(file_fp_cache_snapshot, known_summary_fps_snapshot),
            )
            return pool

        def _flush_inline() -> None:
            nonlocal buffered_bytes
            if not buffered_inputs:
                return
            _ensure_caches()
            # Read the files first: a slow disk must not keep other writers waiting.
            results = [
                _process_file(
                    inp,
                    file_fp_cache=file_fp_cache,
                    known_summary_fps=known_summary_fps,
                    rebuild_missing=rebuild_missing,
                    read_message_indexes=read_message_indexes,
                )
                for inp in buffered_inputs
            ]
            conn.execute("BEGIN IMMEDIATE")
            try:
                for result in results:
                    _record_scan_result(result)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            buffered_inputs.clear()
            buffered_bytes = 0

        def _submit_buffered() -> None:
            nonlocal buffered_bytes
            active_pool = _ensure_pool()
            pending.update(
                active_pool.submit(
                    _process_file_task,
                    inp,
                    rebuild_missing,
                    read_message_indexes,
                )
                for inp in buffered_inputs
            )
            buffered_inputs.clear()
            buffered_bytes = 0

        def _drain_one_or_more() -> None:
            nonlocal pending
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            if not done:
                return
            conn.execute("BEGIN IMMEDIATE")
            try:
                for future in done:
                    _record_scan_result(future.result())
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        def _on_dir_done(dirs: int) -> None:
            stats.dirs_walked = dirs
            if progress is not None:
                progress(stats)

        walker_workers = _DEFAULT_WALKER_WORKERS if force_rebuild or not current_files else None
        try:
            for path, walker_st in _iter_mcap_files(
                root,
                recurse=recurse,
                on_dir_done=_on_dir_done,
                walker_workers=walker_workers,
            ):
                if not is_utf8_path(str(path)):
                    if not is_rescan or retry_errors:  # a server says it only once
                        logger.warning("Skipped, its name is not valid UTF-8: %a", str(path))
                    continue
                stats.discovered += 1
                if not is_rescan:
                    _ensure_session()
                abs_path = str(path)
                current_paths.discard(abs_path)
                if walker_st is not None:
                    st: os.stat_result | None = walker_st
                else:
                    try:
                        st = path.stat()
                    except OSError as exc:
                        stats.errored += 1
                        _bump_error_kind(stats, "io")
                        inp = _ScanInput(path=path, size_bytes=0, mtime_ns=0, inode=0)
                        _record_scan_error(inp, "io", str(exc))
                        if progress is not None:
                            progress(stats)
                        continue
                inp = _ScanInput(
                    path=path,
                    size_bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    inode=st.st_ino,
                )
                if 0 <= time.time() - st.st_mtime < settle_s:
                    continue
                previous = current_files.get(abs_path)
                if (
                    not force_rebuild
                    and previous is not None
                    and previous[0] == inp.size_bytes
                    and previous[1] == inp.mtime_ns
                    and previous[2] is not None
                ):
                    stats.stat_skipped += 1
                    if progress is not None:
                        progress(stats)
                    continue
                if (
                    not force_rebuild
                    and not retry_errors
                    and previous is not None  # else it was gone and needs a new observation
                    and _error_skip(conn, inp, rebuild_missing=rebuild_missing)
                ):
                    stats.error_skipped += 1
                    if progress is not None:
                        progress(stats)
                    continue
                if pool is None and can_inline:
                    buffered_inputs.append(inp)
                    buffered_bytes += inp.size_bytes
                    has_small_batch = (
                        len(buffered_inputs) <= _INLINE_FILE_LIMIT
                        and buffered_bytes <= _INLINE_BYTE_LIMIT
                    )
                    if max_workers == 1 and not has_small_batch:
                        _flush_inline()
                    elif max_workers > 1 and not has_small_batch:
                        _submit_buffered()
                else:
                    pending.add(
                        _ensure_pool().submit(
                            _process_file_task,
                            inp,
                            rebuild_missing,
                            read_message_indexes,
                        )
                    )
                if len(pending) >= max_pending:
                    _drain_one_or_more()

            if buffered_inputs:
                if pool is None and can_inline:
                    _flush_inline()
                else:
                    _submit_buffered()
            while pending:
                _drain_one_or_more()
        finally:
            if pool is not None:
                pool.shutdown()

        for abs_path in sorted(current_paths):
            active_session_id = _ensure_session()
            conn.execute("BEGIN IMMEDIATE")
            try:
                _record_deletion(
                    conn,
                    abs_path,
                    active_session_id,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            stats.deleted += 1
            if progress is not None:
                progress(stats)

        return stats
    finally:
        if session_id is not None:
            finish_session(conn, session_id)
