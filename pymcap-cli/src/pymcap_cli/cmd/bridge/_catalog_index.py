"""Keep the catalog's index up to date in a background process.

It scans the recordings into the database of ``pymcap-cli index`` and makes what is missing for
each one, newest first. The server only reads that database, so a slow recording never holds up
a request.
"""

from __future__ import annotations

import math
import multiprocessing
import shutil
import signal
import sqlite3
import sys
import threading
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    BrokenExecutor,
    Executor,
    Future,
    ProcessPoolExecutor,
    wait,
)
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import platformdirs
from rich.markup import escape

from pymcap_cli.cmd.bridge._catalog_previews import (
    is_readable_version,
    make_previews,
    ns_to_rfc3339,
    previews_dir,
    previews_version,
)
from pymcap_cli.cmd.bridge._shared import console
from pymcap_cli.cmd.index._helpers import _pymcap_cli_version
from pymcap_cli.core.background_process import enter_background
from pymcap_cli.exporters.frame_image import has_video_support
from pymcap_cli.exporters.image_exporter import has_pillow
from pymcap_cli.index.db import open_db
from pymcap_cli.index.derived import (
    IndexedFile,
    load_derived_fields,
    load_summaries,
    lookup_files,
    record_derived,
)
from pymcap_cli.index.scanner import scan

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path
    from types import FrameType

    from pymcap_cli.cmd.bridge._library import RecordingEntry, RecordingLibrary
    from pymcap_cli.index.derived import JsonValue

PREVIEWS_KIND = "previews"
_RESCAN_S = 30
_SETTLE_S = 5
_INDEX_ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error)


def catalog_recordings(library: RecordingLibrary) -> Iterator[tuple[RecordingEntry, Path]]:
    """The recordings a catalog can list: a remote-file source is one MCAP, not a split bag."""
    for entry in library.recordings():
        try:
            path = library.resolve([entry.path])[0]
        except ValueError:
            continue  # deleted since it was listed, or a link to a file that isn't an .mcap
        if not path.is_dir():
            yield entry, path


@dataclass(frozen=True, slots=True)
class _Job:
    path: Path
    label: str
    content_id: int
    summary_fingerprint: str


def _run_job(job: _Job, version: int, store: Path) -> tuple[dict[str, JsonValue], float]:
    started = time.monotonic()
    fields = make_previews(job.path, job.summary_fingerprint, version, store)
    return fields, time.monotonic() - started


class RecordingIndexer:
    """Scan a library and make the previews that its recordings don't have yet."""

    def __init__(
        self,
        library: RecordingLibrary,
        db_path: Path,
        version: int,
        create_executor: Callable[[], Executor],
        *,
        cores: int = 1,
        settle_s: float = _SETTLE_S,
    ) -> None:
        self._library = library
        self._db_path = db_path
        self._store = db_path.parent
        self._version = version
        self._create_executor = create_executor
        self._cores = cores
        self._settle_s = settle_s
        self._executor: Executor | None = None
        self._running: dict[Future[tuple[dict[str, JsonValue], float]], _Job] = {}
        self._failed: set[int] = set()  # tried again after a restart
        self._done = 0

    def run(self, *, rescan_s: float | None = _RESCAN_S) -> None:
        """Index forever, or once when ``rescan_s`` is None."""
        with open_db(self._db_path) as conn:
            while True:
                started = time.monotonic()
                jobs = self._scan(conn)
                next_scan = math.inf
                if rescan_s is not None:
                    # A slow walk, such as over a network, gets longer pauses.
                    now = time.monotonic()
                    next_scan = now + max(rescan_s, 10 * (now - started))
                while (jobs or self._running) and time.monotonic() < next_scan:
                    self._work(conn, jobs, next_scan)
                if not self._running:
                    self._stop_executor()
                if rescan_s is None:
                    return
                time.sleep(max(0, next_scan - time.monotonic()))

    def _stop_executor(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def _scan(self, conn: sqlite3.Connection) -> list[_Job]:
        """Update the database and return what is left to make, the newest recording last."""
        errored = 0
        for root in self._library.scan_roots():
            if root != self._library.root and root.is_dir():
                continue  # a selected split bag, which the catalog leaves out
            errored += scan(
                root,
                conn,
                pymcap_cli_version=_pymcap_cli_version(),
                jobs=1,
                settle_s=self._settle_s,
            ).errored
        if errored:
            console.print(
                f"[yellow]Catalog: files without a readable summary: {errored}.[/] "
                "`pymcap-cli index errors` lists them.",
                soft_wrap=True,
            )
        entries = {str(path): (entry, path) for entry, path in catalog_recordings(self._library)}
        files = lookup_files(conn, entries, PREVIEWS_KIND)
        skipped = self._failed | {job.content_id for job in self._running.values()}
        jobs: dict[int, tuple[int, _Job]] = {}
        for abs_path, file in files.items():
            content = file.content
            if content is None or content.id in skipped or self._is_made(file):
                continue
            entry, path = entries[abs_path]
            job = _Job(path, entry.path, content.id, content.summary_fingerprint)
            jobs[content.id] = (content.start_time_ns, job)
        return [job for _, job in sorted(jobs.values(), key=lambda item: item[0])]

    def _is_made(self, file: IndexedFile) -> bool:
        derived = file.derived
        if file.content is None or derived is None or derived.version < self._version:
            return False
        frames = previews_dir(self._store, file.content.summary_fingerprint, derived.version)
        return not derived.has_error and frames.is_dir()

    def _work(self, conn: sqlite3.Connection, jobs: list[_Job], until: float) -> None:
        while jobs and len(self._running) < self._cores:
            if self._executor is None:
                self._executor = self._create_executor()
            try:
                future = self._executor.submit(_run_job, jobs[-1], self._version, self._store)
            except BrokenExecutor:
                self._stop_executor()
                break
            self._running[future] = jobs.pop()
        timeout = None if until == math.inf else max(0, until - time.monotonic())
        done, _ = wait(self._running, timeout=timeout, return_when=FIRST_COMPLETED)
        for future in done:
            self._record(conn, future, self._running.pop(future), len(jobs))

    def _record(
        self,
        conn: sqlite3.Connection,
        future: Future[tuple[dict[str, JsonValue], float]],
        job: _Job,
        waiting: int,
    ) -> None:
        error = future.exception()
        if isinstance(error, FileNotFoundError) and not job.path.exists():
            return
        if isinstance(error, BrokenExecutor):  # such as out of memory
            self._stop_executor()
        if isinstance(error, Exception):
            self._failed.add(job.content_id)
            record_derived(conn, job.content_id, PREVIEWS_KIND, self._version, error)
            console.print(
                f"[yellow]Catalog index failed[/] {escape(job.label)}: {escape(str(error))}",
                soft_wrap=True,
            )
            return
        fields, duration_s = future.result()
        record_derived(conn, job.content_id, PREVIEWS_KIND, self._version, fields)
        self._done += 1
        total = self._done + len(self._running) + waiting
        console.print(
            f"[dim]Catalog indexed {self._done}/{total}[/] {escape(job.label)} "
            f"[dim]({duration_s:.1f} s)[/]",
            soft_wrap=True,
        )


def _exit_on_sigterm(_signal_number: int, _frame: FrameType | None) -> None:
    for worker in multiprocessing.active_children():
        worker.kill()
    sys.exit()


def _run_indexer(library: RecordingLibrary, db_path: Path, version: int, cores: int) -> None:
    enter_background(cores)
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    # The cache of older versions, which nothing else uses.
    shutil.rmtree(platformdirs.user_cache_path("pymcap_cli_catalog"), ignore_errors=True)

    def create_executor() -> Executor:
        return ProcessPoolExecutor(
            max_workers=cores,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=enter_background,
            initargs=(cores,),
        )

    last_error = ""
    while True:
        try:
            RecordingIndexer(library, db_path, version, create_executor, cores=cores).run()
        except _INDEX_ERRORS as exc:
            if str(exc) != last_error:
                last_error = str(exc)
                console.print(f"[yellow]Catalog index failed:[/] {escape(last_error)}")
        time.sleep(_RESCAN_S)


@dataclass(frozen=True, slots=True)
class IndexProgress:
    done: int
    total: int


class CatalogIndex:
    """What the database knows about recordings, and the process that adds to it."""

    def __init__(self, library: RecordingLibrary, db_path: Path) -> None:
        self.db_path = db_path
        self._library = library
        self._lock = threading.Lock()
        self._summaries: dict[int, dict[str, JsonValue]] = {}
        self._previews: dict[tuple[int, int], dict[str, JsonValue]] = {}
        self._process: multiprocessing.process.BaseProcess | None = None
        self._version = previews_version()
        self._is_available = False
        try:
            with open_db(db_path):  # creates or migrates it
                self._is_available = True
        except _INDEX_ERRORS as exc:
            console.print(
                f"[yellow]Catalog index failed:[/] {escape(f'{db_path}: {exc}')}", soft_wrap=True
            )
        if not has_pillow():
            console.print("[yellow]Catalog previews need Pillow:[/] use pymcap-cli\\[bridge,image]")
        elif not has_video_support():
            console.print(
                "[yellow]Catalog previews of video need ffmpeg:[/] use pymcap-cli\\[bridge,video]"
            )

    @property
    def store(self) -> Path:
        return self.db_path.parent

    def start(self, cores: int) -> None:
        """Index in a process of its own from now on, until ``close``."""
        if not self._is_available:
            return
        self._process = multiprocessing.get_context("spawn").Process(
            target=_run_indexer, args=(self._library, self.db_path, self._version, cores)
        )
        self._process.start()

    def close(self) -> None:
        """Stop indexing; a recording that isn't done is made again next time."""
        if self._process is None:
            return
        self._process.terminate()
        self._process.join(5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()

    def read(
        self, stats: Mapping[str, os.stat_result]
    ) -> tuple[dict[str, dict[str, JsonValue]], IndexProgress]:
        """Catalog fields of the files that are indexed as they are now, by path."""
        if self._is_available:
            with suppress(*_INDEX_ERRORS):  # such as a deleted database
                return self._read(stats)
        return {}, IndexProgress(0, 0)

    def _read(
        self, stats: Mapping[str, os.stat_result]
    ) -> tuple[dict[str, dict[str, JsonValue]], IndexProgress]:
        with open_db(self.db_path, read_only=True) as conn, self._lock:
            files = {
                path: file
                for path, file in lookup_files(conn, stats, PREVIEWS_KIND).items()
                if file.size_bytes == stats[path].st_size
                and file.mtime_ns == stats[path].st_mtime_ns
            }
            self._load(conn, files)
            fields: dict[str, dict[str, JsonValue]] = {}
            done = 0
            for path, file in files.items():
                if file.content is None:
                    done += 1  # it has no readable summary
                    continue
                fields[path] = dict(self._summaries[file.content.id])
                if file.derived is not None:
                    done += file.derived.version >= self._version
                    key = (file.content.id, file.derived.updated_at_ns)
                    fields[path].update(self._previews.get(key, {}))
            return fields, IndexProgress(done, len(stats))

    def _load(self, conn: sqlite3.Connection, files: dict[str, IndexedFile]) -> None:
        """Read what isn't in memory yet."""
        contents = {file.content.id for file in files.values() if file.content is not None}
        for content_id, summary in load_summaries(conn, contents - self._summaries.keys()).items():
            fields: dict[str, JsonValue] = {
                "topics": summary.topics,
                "messages": summary.message_count,
            }
            if summary.message_count:
                fields["start"] = ns_to_rfc3339(summary.start_time_ns)
                fields["end"] = ns_to_rfc3339(summary.end_time_ns)
            self._summaries[content_id] = fields
        missing = {
            file.content.id: file.derived.updated_at_ns
            for file in files.values()
            if file.content is not None
            and file.derived is not None
            and is_readable_version(file.derived.version)
            and (file.content.id, file.derived.updated_at_ns) not in self._previews
        }
        for content_id, fields in load_derived_fields(conn, missing, PREVIEWS_KIND).items():
            self._previews[content_id, missing[content_id]] = fields
