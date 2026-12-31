"""Keep the catalog's index up to date in a background process.

It scans the recordings into the database of ``pymcap-cli index`` and makes what is missing for
each one, newest first. The server only reads that database, so a slow recording never holds up
a request.
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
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
from functools import partial
from itertools import groupby
from multiprocessing import resource_tracker
from pathlib import Path
from typing import TYPE_CHECKING, cast

import platformdirs
from rich.markup import escape

from pymcap_cli.cmd.bridge._catalog_parts import (
    merge_counts,
    merge_details,
    merge_listed,
    merge_topics,
)
from pymcap_cli.cmd.bridge._catalog_previews import (
    is_readable_version,
    make_previews,
    ns_to_rfc3339,
    previews_file,
    previews_version,
    remove_stale_previews,
)
from pymcap_cli.cmd.bridge._shared import console
from pymcap_cli.cmd.index._helpers import _pymcap_cli_version
from pymcap_cli.core.background_process import enter_background
from pymcap_cli.exporters.frame_image import has_video_support
from pymcap_cli.exporters.image_exporter import has_pillow
from pymcap_cli.image_search.space import SIGLIP2_B32
from pymcap_cli.index.db import open_db
from pymcap_cli.index.derived import (
    IndexedFile,
    find_abandoned,
    forget_derived,
    load_derived_fields,
    load_derived_fingerprints,
    load_derived_version,
    load_summaries,
    load_topic_counts,
    lookup_files,
    record_derived,
)
from pymcap_cli.index.fingerprint import fingerprint_stream
from pymcap_cli.index.scanner import scan

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from types import FrameType

    from pymcap_cli.cmd.bridge._catalog_images import ImageSearcher
    from pymcap_cli.cmd.bridge._catalog_parts import DetailFields, ListedFields
    from pymcap_cli.cmd.bridge._library import RecordingFile, RecordingLibrary
    from pymcap_cli.image_search.model import Device
    from pymcap_cli.index.derived import JsonValue, TopicSchema

PREVIEWS_KIND = "previews"
# With the model: versions with different models can use one database and don't replace the other's.
IMAGE_SEARCH_KIND = f"image-search/{SIGLIP2_B32.name}"
_IMAGE_SEARCH_FORMAT = 1  # raise it to index the pictures of every recording again
_PAUSE_S = 600
_CLEANUP_S = 86_400
# Long enough for a drive that is unplugged for a while.
_KEEP_ABANDONED_NS = 30 * 86_400 * 10**9
_RESCAN_S = 30
_SETTLE_S = 30
_MAX_WORKERS = 61  # of a process pool on Windows
_INDEX_ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error)


def has_image_search() -> bool:
    """Whether the image-search extra is installed."""
    modules = ("numpy", "onnxruntime", "PIL", "tokenizers")
    return all(importlib.util.find_spec(module) is not None for module in modules)


def image_search_version() -> int:
    """Grows once video can be read. The vectors know their model themselves."""
    return _IMAGE_SEARCH_FORMAT * 10 + has_video_support()


@dataclass(frozen=True, slots=True)
class _Job:
    path: Path
    label: str
    fingerprint: str


@dataclass(frozen=True, slots=True)
class _Outcome:
    fields: dict[str, JsonValue]
    duration_s: float


class IndexPausedError(RuntimeError):
    """A stage would fail for every recording at the moment."""


class RecordingChangedError(Exception):
    """The file at the path is no longer the one that was scanned."""


def check_unchanged(path: Path, fingerprint: str) -> None:
    with path.open("rb") as stream:
        current = fingerprint_stream(stream, os.fstat(stream.fileno()).st_size)
    if current != fingerprint:
        raise RecordingChangedError("the file changed while it was indexed")


def _run_previews(job: _Job, version: int, store: Path) -> _Outcome:
    started = time.monotonic()
    verify = partial(check_unchanged, job.path, job.fingerprint)
    fields = make_previews(job.path, job.fingerprint, version, store, verify=verify)
    return _Outcome(fields, time.monotonic() - started)


def _run_image_search(
    job: _Job, version: int, store: Path, device: Device, threads: int
) -> _Outcome:
    from pymcap_cli.cmd.bridge._catalog_images import embed_recording  # noqa: PLC0415

    started = time.monotonic()
    fields = embed_recording(job.path, job.fingerprint, version, store, device, threads)
    return _Outcome(fields, time.monotonic() - started)


class _Stage:
    """One kind of result, made in worker processes for every recording that doesn't have it."""

    def __init__(
        self,
        kind: str,
        label: str,
        version: int,
        run: Callable[[_Job], _Outcome],
        list_made: Callable[[], Mapping[str, int]],
        find_existing: Callable[[Mapping[str, int]], set[str]],
        remove: Callable[[str], None],
        discard: Callable[[str], None],
        create_executor: Callable[[], Executor],
        *,
        workers: int,
    ) -> None:
        """``list_made`` returns the version made for each fingerprint, if the results know it
        themselves. ``find_existing`` gets the version recorded for each, and returns the
        fingerprints whose files are still there. ``remove`` deletes what was made for one,
        and ``discard`` only what this version made, next to the result of a newer one.
        """
        self.running: dict[Future[_Outcome], _Job] = {}
        self._kind = kind
        self._label = label
        self._version = version
        self._run = run
        self._list_made = list_made
        self._find_existing = find_existing
        self._remove = remove
        self._discard = discard
        self._create_executor = create_executor
        self._workers = workers
        self._executor: Executor | None = None
        self._jobs: list[_Job] = []  # the last one is next
        self._failed: set[str] = set()  # tried again after a restart
        # Ran when a worker process died, such as from too little memory. Each runs alone next
        # time, which shows whose fault it was.
        self._suspects: set[str] = set()
        self._changed: set[str] = set()
        self._done = 0
        self._paused_until = -math.inf
        self._pause_reason = ""

    @property
    def is_busy(self) -> bool:
        return bool(self._jobs or self.running)

    def forget_failures(self) -> None:
        self._failed.clear()

    def plan(self, conn: sqlite3.Connection, labels: Mapping[str, str]) -> None:
        """Find what is left to make for the files in ``labels``, the newest recording first."""
        self._jobs = []
        if time.monotonic() < self._paused_until:
            return
        try:
            self._adopt(conn)
            files = lookup_files(conn, labels, self._kind)
            existing = self._find_existing(
                {
                    file.fingerprint: file.derived.version
                    for file in files.values()
                    if file.derived is not None
                    and file.derived.version >= self._version
                    and not file.derived.has_error
                }
            )
        except IndexPausedError as exc:
            self._pause(str(exc))
            return
        skipped = self._failed | {job.fingerprint for job in self.running.values()}
        jobs: dict[str, tuple[int, _Job]] = {}
        for abs_path, file in files.items():
            content = file.content
            if content is None or file.fingerprint in skipped or file.fingerprint in existing:
                continue
            job = _Job(Path(abs_path), labels[abs_path], file.fingerprint)
            jobs[file.fingerprint] = (content.start_time_ns, job)
        self._jobs = [job for _, job in sorted(jobs.values(), key=lambda item: item[0])]

    def _adopt(self, conn: sqlite3.Connection) -> None:
        """Record the results that this database doesn't know, such as after it was deleted."""
        versions = self._list_made()
        for fingerprint in versions.keys() - load_derived_fingerprints(conn, self._kind):
            record_derived(conn, fingerprint, self._kind, versions[fingerprint], {})

    def remove_abandoned(self, conn: sqlite3.Connection) -> None:
        """Delete the results for recordings that have been gone for a long time."""
        gone_before_ns = time.time_ns() - _KEEP_ABANDONED_NS
        for fingerprint in find_abandoned(conn, self._kind, gone_before_ns):
            try:
                self._remove(fingerprint)
            except (ImportError, *_INDEX_ERRORS) as exc:
                console.print(
                    f"[yellow]Catalog {self._label} can't be cleaned up:[/] {escape(str(exc))}",
                    soft_wrap=True,
                )
                return
            # Only now: a crash in between must not leave files that nothing knows about.
            forget_derived(conn, fingerprint, self._kind)

    def start_jobs(self) -> None:
        while self._jobs and len(self.running) < self._workers and not self._is_suspect_next():
            if self._executor is None:
                self._executor = self._create_executor()
            try:
                future = self._executor.submit(self._run, self._jobs[-1])
            except BrokenExecutor:
                self.stop_executor()
                break
            self.running[future] = self._jobs.pop()

    def _is_suspect_next(self) -> bool:
        """Whether the next job has to wait because a suspect is running or is the next one."""
        together = {self._jobs[-1].fingerprint, *(job.fingerprint for job in self.running.values())}
        return bool(self.running) and not self._suspects.isdisjoint(together)

    def stop_executor(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def record(self, conn: sqlite3.Connection, future: Future[_Outcome]) -> None:
        job = self.running.pop(future)
        error = future.exception()
        if isinstance(error, FileNotFoundError) and not job.path.exists():
            return
        if isinstance(error, RecordingChangedError) and job.fingerprint not in self._changed:
            # The next scan notices, unless the file still has the same size and time.
            self._changed.add(job.fingerprint)
            return
        if isinstance(error, IndexPausedError):
            self._pause(str(error))
            return
        if isinstance(error, BrokenExecutor):  # such as out of memory
            self.stop_executor()
            if job.fingerprint not in self._suspects:
                self._suspects.add(job.fingerprint)
                self._jobs.insert(0, job)
                return
        if isinstance(error, Exception):
            record_derived(conn, job.fingerprint, self._kind, self._version, error)
            self._failed.add(job.fingerprint)
            console.print(
                f"[yellow]Catalog {self._label} failed[/] {escape(job.label)}: "
                f"{escape(str(error))}",
                soft_wrap=True,
            )
            return
        outcome = future.result()
        conn.execute("BEGIN IMMEDIATE")
        try:
            # The result of a newer version stays. If that one isn't recorded yet, it has replaced
            # this one or will record later, because it waits for this transaction.
            made = load_derived_version(conn, job.fingerprint, self._kind) or 0
            if made > self._version and self._find_existing({job.fingerprint: made}):
                self._discard(job.fingerprint)
            elif self._find_existing({job.fingerprint: self._version}):
                record_derived(conn, job.fingerprint, self._kind, self._version, outcome.fields)
        except IndexPausedError as exc:
            self._pause(str(exc))
            return
        finally:
            conn.execute("COMMIT")
        self._done += 1
        total = self._done + len(self.running) + len(self._jobs)
        console.print(
            f"[dim]Catalog {self._label} {self._done}/{total}[/] {escape(job.label)} "
            f"[dim]({outcome.duration_s:.1f} s)[/]",
            soft_wrap=True,
        )

    def _pause(self, reason: str) -> None:
        self._jobs = []
        self._paused_until = time.monotonic() + _PAUSE_S
        if reason != self._pause_reason:
            self._pause_reason = reason
            console.print(
                f"[yellow]Catalog {self._label} is paused:[/] {escape(reason)}", soft_wrap=True
            )


class RecordingIndexer:
    """Scan a library and make the results that its recordings don't have yet.

    That is the previews, and then, with an ``image_search`` device, the vectors to search by.
    """

    def __init__(
        self,
        library: RecordingLibrary,
        db_path: Path,
        version: int,
        create_executor: Callable[[], Executor],
        *,
        cores: int = 1,
        image_search: Device | None = None,
        settle_s: float = _SETTLE_S,
    ) -> None:
        self._library = library
        self._db_path = db_path
        self._settle_s = settle_s
        self._is_first_scan = True
        self._next_cleanup = -math.inf
        store = db_path.parent
        self._store = store

        def find_existing_previews(versions: Mapping[str, int]) -> set[str]:
            return {
                fingerprint
                for fingerprint, made_version in versions.items()
                if previews_file(store, fingerprint, made_version).is_file()
            }

        def remove_previews(fingerprint: str) -> None:
            with suppress(FileNotFoundError):
                shutil.rmtree(store / "previews" / fingerprint)

        def discard_previews(fingerprint: str) -> None:
            with suppress(OSError):
                previews_file(store, fingerprint, version).unlink()

        def remove_vectors(fingerprint: str) -> None:
            from pymcap_cli.cmd.bridge._catalog_images import open_vector_store  # noqa: PLC0415

            open_vector_store(store).delete(fingerprint)

        def list_embedded() -> dict[str, int]:
            try:
                from pymcap_cli.cmd.bridge._catalog_images import (  # noqa: PLC0415
                    open_vector_store,
                )

                return open_vector_store(store).versions()
            except (ImportError, *_INDEX_ERRORS) as exc:
                raise IndexPausedError(f"{type(exc).__name__}: {exc}") from exc

        def find_embedded(versions: Mapping[str, int]) -> set[str]:
            made = list_embedded()
            return {fp for fp, version in versions.items() if made.get(fp, -1) >= version}

        # In this order: a stage starts nothing while an earlier one has something to do.
        self._stages = [
            _Stage(
                PREVIEWS_KIND,
                "index",
                version,
                partial(_run_previews, version=version, store=store),
                dict,
                find_existing_previews,
                remove_previews,
                discard_previews,
                create_executor,
                workers=cores,
            )
        ]
        if image_search is not None:
            self._stages.append(
                _Stage(
                    IMAGE_SEARCH_KIND,
                    "image search",
                    image_search_version(),
                    partial(
                        _run_image_search,
                        version=image_search_version(),
                        store=store,
                        device=image_search,
                        threads=cores,
                    ),
                    list_embedded,
                    find_embedded,
                    remove_vectors,
                    lambda _: None,  # the store keeps one version of a recording
                    create_executor,
                    workers=1,  # the model uses all the cores by itself
                )
            )

    def run(self, *, rescan_s: float | None = _RESCAN_S) -> None:
        """Index forever, or once when ``rescan_s`` is None."""
        remove_stale_previews(self._store)
        try:
            with open_db(self._db_path) as conn:
                database = self._db_path.stat()
                while True:
                    if not self._db_path.exists() or not os.path.samestat(
                        database, self._db_path.stat()
                    ):
                        for stage in self._stages:
                            stage.forget_failures()  # their errors were in the old database
                        raise FileNotFoundError(f"{self._db_path} was deleted")
                    pause_s = self._scan(conn, rescan_s or 0)
                    next_scan = math.inf if rescan_s is None else time.monotonic() + pause_s
                    while (
                        any(stage.is_busy for stage in self._stages)
                        and time.monotonic() < next_scan
                    ):
                        self._work(conn, next_scan)
                    if rescan_s is None:
                        return
                    time.sleep(max(0, next_scan - time.monotonic()))
        finally:
            for stage in self._stages:
                stage.stop_executor()

    def _scan(self, conn: sqlite3.Connection, pause_s: float) -> float:
        """Update the database and plan what is left to make.

        Returns the pause until the next scan, at least ``pause_s``.
        """
        started = time.monotonic()
        errored = 0
        has_changes = False
        for root in self._library.scan_roots():
            stats = scan(
                root,
                conn,
                pymcap_cli_version=_pymcap_cli_version(),
                jobs=1,
                retry_errors=self._is_first_scan,
                settle_s=self._settle_s,
                is_rescan=True,
            )
            errored += stats.errored
            has_changes |= stats.indexed + stats.fingerprint_reused > 0
        if not has_changes:
            # A slow walk alone, such as over a network, gets longer pauses.
            pause_s = max(pause_s, 10 * (time.monotonic() - started))
        if errored and self._is_first_scan:
            console.print(
                f"[yellow]Catalog: files without a readable summary: {errored}.[/] "
                "`pymcap-cli index errors` lists them.",
                soft_wrap=True,
            )
        self._is_first_scan = False
        labels = {file.file: file.path for file in self._library.files()}
        for stage in self._stages:
            stage.plan(conn, labels)
        if time.monotonic() >= self._next_cleanup:
            self._next_cleanup = time.monotonic() + _CLEANUP_S
            for stage in self._stages:
                stage.remove_abandoned(conn)
        return pause_s

    def _work(self, conn: sqlite3.Connection, until: float) -> None:
        for stage in self._stages:
            stage.start_jobs()
            if stage.is_busy:
                break
        running = [future for stage in self._stages for future in stage.running]
        timeout = None if until == math.inf else max(0, until - time.monotonic())
        done, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
        for stage in self._stages:
            for future in done & stage.running.keys():
                stage.record(conn, future)
            if not stage.is_busy:
                stage.stop_executor()  # its processes hold memory


def _exit_on_sigterm(_signal_number: int, _frame: FrameType | None) -> None:
    for worker in multiprocessing.active_children():
        worker.kill()
    sys.exit()


def _run_indexer(
    library: RecordingLibrary,
    db_path: Path,
    version: int,
    cores: int,
    image_search: Device | None,
) -> None:
    enter_background(cores)
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    # The cache of older versions, which nothing else uses.
    shutil.rmtree(platformdirs.user_cache_path("pymcap_cli_catalog"), ignore_errors=True)

    def create_executor() -> Executor:
        return ProcessPoolExecutor(
            max_workers=min(cores, _MAX_WORKERS),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=enter_background,
            initargs=(cores,),
        )

    indexer = RecordingIndexer(
        library, db_path, version, create_executor, cores=cores, image_search=image_search
    )
    last_error = ""
    while True:
        try:
            indexer.run()
        except Exception as exc:  # noqa: BLE001 - the server runs on without anyone to restart this
            if str(exc) != last_error:
                last_error = str(exc)
                console.print(
                    f"[yellow]Catalog index failed:[/] {type(exc).__name__}: {escape(last_error)}",
                    soft_wrap=True,
                )
        time.sleep(_RESCAN_S)


@dataclass(frozen=True, slots=True)
class IndexProgress:
    done: int
    total: int


@dataclass(frozen=True, slots=True)
class ListedRecording:
    fields: ListedFields
    topics: tuple[TopicSchema, ...]
    # Of a split recording: Digitalis loads the details again when their URL changes, which more
    # indexed files don't always show in the other fields.
    revision: str = ""


@dataclass(frozen=True, slots=True)
class _CachedRecording:
    file: IndexedFile
    recording: ListedRecording


@dataclass(frozen=True, slots=True)
class _MergedRecording:
    parts: tuple[ListedRecording, ...]
    recording: ListedRecording


class CatalogIndex:
    """What the database knows about recordings, and the process that adds to it."""

    def __init__(
        self, library: RecordingLibrary, db_path: Path, *, image_search: Device | None = None
    ) -> None:
        self.db_path = db_path
        self.image_searcher: ImageSearcher | None = None
        self._image_search = image_search
        self._library = library
        self._lock = threading.Lock()
        self._listed: dict[str, _CachedRecording] = {}
        self._merged: dict[str, _MergedRecording] = {}
        self._process: multiprocessing.process.BaseProcess | None = None
        self._process_lock = threading.Lock()
        self._supervisor: threading.Thread | None = None
        self._is_closing = threading.Event()
        self._version = previews_version()
        self._is_usable = False
        try:
            with open_db(db_path):  # creates or migrates it
                self._is_usable = True
        except _INDEX_ERRORS as exc:
            console.print(
                f"[yellow]Catalog index failed:[/] {escape(f'{db_path}: {exc}')}", soft_wrap=True
            )
        if image_search is not None:
            try:
                from pymcap_cli.cmd.bridge._catalog_images import ImageSearcher  # noqa: PLC0415

                self.image_searcher = ImageSearcher(self.store)
            except (ImportError, *_INDEX_ERRORS) as exc:
                self._image_search = None
                console.print(
                    f"[yellow]Catalog image search can't be used:[/] {escape(str(exc))}",
                    soft_wrap=True,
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

    def start(self, cores: int, *, restart_s: float = _RESCAN_S) -> None:
        """Index in a process of its own from now on, until ``close``."""
        self._supervisor = threading.Thread(
            target=self._supervise, args=(cores, restart_s), daemon=True
        )
        self._supervisor.start()
        # Python waits for the process at exit, so it has to end even if close() was interrupted.
        atexit.register(self.close)

    def _supervise(self, cores: int, restart_s: float) -> None:
        """Start the process, and again when it dies, such as from too little memory."""
        while True:
            with self._process_lock:
                if self._is_closing.is_set():
                    return
                process = multiprocessing.get_context("spawn").Process(
                    target=_run_indexer,
                    args=(self._library, self.db_path, self._version, cores, self._image_search),
                )
                with suppress(OSError):  # such as too many processes
                    if sys.platform != "win32":
                        # The process inherits this: Ctrl-C in the terminal must not end it while
                        # it starts. Python before 3.13 undoes it when it starts the resource
                        # tracker, so that comes first.
                        resource_tracker.ensure_running()
                        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
                    process.start()
                    self._process = process
            if self._process is process:
                process.join()
            if self._is_closing.is_set():
                return
            console.print("[yellow]Catalog index stopped unexpectedly;[/] starting it again")
            if self._is_closing.wait(restart_s):
                return

    def close(self) -> None:
        """Stop indexing; a recording that isn't done is made again next time."""
        with self._process_lock:
            self._is_closing.set()
            if self._process is not None:
                self._process.terminate()
        if self._supervisor is None:
            return
        self._supervisor.join(5)
        if self._supervisor.is_alive() and self._process is not None:
            self._process.kill()
            self._supervisor.join()

    def read(
        self, files: Sequence[RecordingFile]
    ) -> tuple[dict[str, ListedRecording], IndexProgress]:
        """What the list shows of the recordings that are indexed as they are now, by their name.

        Of a split recording it shows what the files that are indexed have together.
        """
        with (
            suppress(*_INDEX_ERRORS),  # such as a deleted database
            open_db(self.db_path, read_only=True) as conn,
            self._lock,
        ):
            return self._read(conn, files)
        # It is made again, unless it could not be opened in the first place.
        total = len({file.recording for file in files}) if self._is_usable else 0
        return {}, IndexProgress(0, total)

    def read_fingerprints(self, files: Sequence[RecordingFile]) -> dict[str, str]:
        """What identifies the bytes of each file that is indexed as it is now, by path."""
        with open_db(self.db_path, read_only=True) as conn:
            indexed = _lookup_current(conn, files)
            return {path: file.fingerprint for path, file in indexed.items()}

    def _read(
        self, conn: sqlite3.Connection, files: Sequence[RecordingFile]
    ) -> tuple[dict[str, ListedRecording], IndexProgress]:
        indexed = _lookup_current(conn, files)
        listed = self._listed = self._read_files(conn, indexed, self._listed)
        recordings: dict[str, ListedRecording] = {}
        merged: dict[str, _MergedRecording] = {}
        known_topics = {
            id(known.recording.topics): known.recording.topics for known in self._merged.values()
        }
        topic_sets = {topics: topics for topics in known_topics.values()}
        done = total = 0
        for name, group in groupby(files, key=lambda file: file.recording):
            paths = [file.file for file in group]
            total += 1
            done += all(path in indexed and self._is_done(indexed[path]) for path in paths)
            parts = tuple(listed[path].recording for path in paths if path in listed)
            if len(parts) == 1:
                recordings[name] = parts[0]
            elif parts:
                known = self._merged.get(name)
                if known is None or list(map(id, known.parts)) != list(map(id, parts)):
                    known = _MergedRecording(parts, _merge_recordings(parts, topic_sets))
                merged[name] = known
                recordings[name] = known.recording
        self._merged = merged
        return recordings, IndexProgress(done, total)

    def _is_done(self, file: IndexedFile) -> bool:
        # One without content has no readable summary.
        return file.content is None or (
            file.derived is not None and file.derived.version >= self._version
        )

    def _read_files(
        self,
        conn: sqlite3.Connection,
        indexed: Mapping[str, IndexedFile],
        known_files: Mapping[str, _CachedRecording],
    ) -> dict[str, _CachedRecording]:
        listed: dict[str, _CachedRecording] = {}
        missing: dict[str, IndexedFile] = {}
        for path, file in indexed.items():
            cached = known_files.get(path)
            if cached is not None and cached.file == file:
                listed[path] = cached
            elif file.content is not None:
                missing[path] = file
        summaries = load_summaries(conn, {f.content.id for f in missing.values() if f.content})
        previews = load_derived_fields(
            conn, _readable_fingerprints(missing.values()), PREVIEWS_KIND, "list"
        )
        # Recordings of one robot share one object, also when they are read one after the other.
        known = {id(cached.recording.topics): cached.recording.topics for cached in listed.values()}
        topic_sets = {topics: topics for topics in known.values()}
        for path, file in missing.items():
            assert file.content is not None
            summary = summaries[file.content.id]
            fields: ListedFields = {"messages": summary.message_count}
            if summary.message_count:
                if summary.start_time_ns is not None:
                    fields["start"] = ns_to_rfc3339(summary.start_time_ns)
                if summary.end_time_ns is not None:
                    fields["end"] = ns_to_rfc3339(summary.end_time_ns)
            fields.update(cast("ListedFields", previews.get(file.fingerprint, {})))
            topics = topic_sets.setdefault(summary.topics, summary.topics)
            listed[path] = _CachedRecording(file, ListedRecording(fields, topics))
        return listed

    def read_details(self, files: Sequence[RecordingFile]) -> dict[str, JsonValue] | None:
        """All topics, tracks and previews of the recording with these files, if it is indexed."""
        with suppress(*_INDEX_ERRORS), open_db(self.db_path, read_only=True) as conn:
            listed = self._read_files(conn, _lookup_current(conn, files), {})
            parts = [cached for file in files if (cached := listed.get(file.file)) is not None]
            if not parts:
                return None
            counts = merge_counts(
                load_topic_counts(conn, part.file.content.id)
                for part in parts
                if part.file.content is not None
            )
            topics: list[JsonValue] = []
            for topic, count in counts.items():
                fields: dict[str, JsonValue] = {"name": topic.topic, "schema": topic.schema}
                if count is not None:
                    fields["messages"] = count
                topics.append(fields)
            previews = load_derived_fields(
                conn, _readable_fingerprints(part.file for part in parts), PREVIEWS_KIND, "details"
            )
            details = [previews.get(part.file.fingerprint, {}) for part in parts]
            if len(parts) == 1:
                return {"topics": topics, **details[0]}
            merged = merge_details(
                [
                    (part.recording.fields, cast("DetailFields", fields))
                    for part, fields in zip(parts, details, strict=True)
                ]
            )
            return {"topics": topics, **cast("dict[str, JsonValue]", merged)}
        return None


def _merge_recordings(
    parts: tuple[ListedRecording, ...],
    topic_sets: dict[tuple[TopicSchema, ...], tuple[TopicSchema, ...]],
) -> ListedRecording:
    topics = parts[0].topics
    if any(part.topics is not topics for part in parts):
        topics = merge_topics(part.topics for part in parts)
    topics = topic_sets.setdefault(topics, topics)
    fields = [part.fields for part in parts]
    revision = hashlib.blake2b(json.dumps(fields).encode(), digest_size=4).hexdigest()
    return ListedRecording(merge_listed(fields), topics, revision)


def _lookup_current(
    conn: sqlite3.Connection, files: Sequence[RecordingFile]
) -> dict[str, IndexedFile]:
    """The files that haven't changed since they were indexed, by path."""
    indexed = lookup_files(conn, [file.file for file in files], PREVIEWS_KIND)
    return {
        file.file: found
        for file in files
        if (found := indexed.get(file.file)) is not None
        and (found.size_bytes, found.mtime_ns) == (file.size_bytes, file.mtime_ns)
    }


def _readable_fingerprints(files: Iterable[IndexedFile]) -> set[str]:
    return {
        file.fingerprint
        for file in files
        if file.derived is not None and is_readable_version(file.derived.version)
    }
