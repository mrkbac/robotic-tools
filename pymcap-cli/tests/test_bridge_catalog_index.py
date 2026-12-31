"""Tests for the background index behind the Digitalis catalog."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import sys
import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING

import pymcap_cli.cmd.bridge._catalog_index as catalog_index_module
import pymcap_cli.index.scanner as scanner_module
import pytest
from pymcap_cli.cmd.bridge._catalog import create_catalog
from pymcap_cli.cmd.bridge._catalog_index import CatalogIndex, RecordingIndexer
from pymcap_cli.cmd.bridge._catalog_previews import previews_version
from pymcap_cli.cmd.bridge._library import RecordingLibrary
from pymcap_cli.index.db import open_db
from pymcap_cli.index.derived import lookup_files
from small_mcap import McapWriter

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from multiprocessing.process import BaseProcess
    from pathlib import Path

    from pymcap_cli.index.derived import JsonValue

_START_NS = 1_700_000_000_000_000_000
_VERSION = 12


def _write(
    path: Path,
    *,
    topic: str = "/LIDAR_TOP",
    start_ns: int = _START_NS,
    payload: bytes = b"payload",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer = McapWriter(stream)
        writer.start()
        writer.add_schema(1, "example/Raw", "text", b"bytes data")
        writer.add_channel(1, topic, "raw", 1)
        writer.add_message(1, start_ns, payload, publish_time=start_ns)
        writer.finish()
    return path


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the recordings that previews were made of, instead of making them."""
    names: list[str] = []

    def make_previews(
        path: Path, fingerprint: str, version: int, store: Path, *, verify: Callable[[], None]
    ) -> dict[str, JsonValue]:
        names.append(path.name)
        if "broken" in path.name:
            raise ValueError("no chunks")
        verify()
        frames = catalog_index_module.previews_file(store, fingerprint, version)
        frames.parent.mkdir(parents=True, exist_ok=True)
        frames.touch()
        return {"list": {"thumbnail": f"{path.name}-{version}.jpg"}, "details": {}}

    monkeypatch.setattr(catalog_index_module, "make_previews", make_previews)
    monkeypatch.setattr(catalog_index_module, "previews_version", lambda: _VERSION)
    return names


def _index(
    library: RecordingLibrary,
    tmp_path: Path,
    *,
    version: int = _VERSION,
    settle_s: float = 0,
    create_executor: Callable[[], Executor] = lambda: ThreadPoolExecutor(1),
) -> None:
    db_path = tmp_path / "store" / "index.sqlite"
    RecordingIndexer(library, db_path, version, create_executor, settle_s=settle_s).run(
        rescan_s=None
    )


def _catalog(library: RecordingLibrary, tmp_path: Path) -> dict[str, JsonValue]:
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")
    return create_catalog(library, index)


def _thumbnails(catalog: Mapping[str, JsonValue]) -> dict[str, str | None]:
    return {recording["id"]: recording.get("thumbnail") for recording in catalog["recordings"]}


def test_recording_indexer_makes_the_newest_recording_first(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    for name, start_ns in (("b", 2), ("a", 3), ("c", 1)):
        _write(root / f"{name}.mcap", start_ns=_START_NS + start_ns)
    library = RecordingLibrary(root)

    _index(library, tmp_path)

    assert made == ["a.mcap", "b.mcap", "c.mcap"]
    assert _thumbnails(_catalog(library, tmp_path)) == {
        "a.mcap": "a.mcap-12.jpg",
        "b.mcap": "b.mcap-12.jpg",
        "c.mcap": "c.mcap-12.jpg",
    }


def test_recording_indexer_keeps_previews_of_a_moved_recording(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    recording = _write(root / "example.mcap")
    library = RecordingLibrary(root)
    _index(library, tmp_path)
    (root / "scene").mkdir()
    recording.rename(root / "scene" / "moved.mcap")

    _index(library, tmp_path)

    assert made == ["example.mcap"]
    assert _thumbnails(_catalog(library, tmp_path)) == {"scene/moved.mcap": "example.mcap-12.jpg"}


def test_recording_indexer_indexes_a_changed_recording_again(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    recording = _write(root / "example.mcap", topic="/LIDAR_TOP")
    library = RecordingLibrary(root)
    _index(library, tmp_path)

    _write(recording, topic="/CAM_FRONT_LEFT")
    outdated = _catalog(library, tmp_path)
    _index(library, tmp_path)

    assert "topicSet" not in outdated["recordings"][0]
    assert outdated["topicSets"] == []
    assert outdated["indexing"] == {"done": 0, "total": 1}
    assert made == ["example.mcap", "example.mcap"]
    [topics] = _catalog(library, tmp_path)["topicSets"]
    assert [topic["name"] for topic in topics] == ["/CAM_FRONT_LEFT"]


def test_recording_indexer_makes_previews_again_for_a_newer_version_only(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    library = RecordingLibrary(root)

    for version in (11, 12, 11):
        _index(library, tmp_path, version=version)

    assert len(made) == 2
    assert _thumbnails(_catalog(library, tmp_path)) == {"example.mcap": "example.mcap-12.jpg"}


def test_recording_indexer_makes_deleted_previews_again(tmp_path: Path, made: list[str]) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    library = RecordingLibrary(root)
    _index(library, tmp_path)

    shutil.rmtree(tmp_path / "store" / "previews")
    _index(library, tmp_path)

    assert len(made) == 2


def test_recording_indexer_retries_a_failed_recording_after_a_restart(
    tmp_path: Path, made: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "recordings"
    _write(root / "broken.mcap", start_ns=_START_NS + 1)
    _write(root / "example.mcap")
    library = RecordingLibrary(root)

    _index(library, tmp_path)
    catalog = _catalog(library, tmp_path)
    _index(library, tmp_path)

    assert _thumbnails(catalog) == {"broken.mcap": None, "example.mcap": "example.mcap-12.jpg"}
    assert catalog["recordings"][0]["messages"] == 1
    assert "indexing" not in catalog
    assert made == ["broken.mcap", "example.mcap", "broken.mcap"]
    assert "Catalog index failed broken.mcap: no chunks" in capsys.readouterr().out


def test_recording_indexer_waits_until_a_recording_is_complete(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    recording = _write(root / "example.mcap")
    library = RecordingLibrary(root)

    _index(library, tmp_path, settle_s=60)
    assert made == []
    assert _catalog(library, tmp_path)["indexing"] == {"done": 0, "total": 1}

    a_minute_ago = time.time() - 61
    os.utime(recording, (a_minute_ago, a_minute_ago))
    _index(library, tmp_path, settle_s=60)
    assert made == ["example.mcap"]


def test_recording_indexer_reads_only_the_selected_recordings(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    selected = (_write(root / "a" / "example.mcap"), _write(root / "b" / "other.mcap", topic="/b"))
    _write(root / "a" / "not-selected.mcap", topic="/c")

    _index(RecordingLibrary.from_paths(selected), tmp_path)

    with open_db(tmp_path / "store" / "index.sqlite", read_only=True) as conn:
        paths = {path for (path,) in conn.execute("SELECT abs_path FROM current_file")}
    assert paths == {str(path) for path in selected}
    assert sorted(made) == ["example.mcap", "other.mcap"]


@pytest.mark.usefixtures("made")
def test_recording_indexer_blames_only_the_recording_that_kills_its_worker(
    tmp_path: Path,
) -> None:
    class CrashingExecutor(Executor):
        """Like a process pool: once a worker dies, everything that runs with it fails."""

        def __init__(self) -> None:
            self._is_broken = False

        def submit(self, fn: Callable, /, *args, **_kwargs) -> Future:
            future: Future = Future()
            self._is_broken |= args[0].label == "killer.mcap"
            if self._is_broken:
                future.set_exception(BrokenProcessPool("a worker died"))
            else:
                future.set_result(fn(*args))
            return future

    root = tmp_path / "recordings"
    _write(root / "killer.mcap", start_ns=_START_NS + 1)
    _write(root / "a.mcap")
    _write(root / "b.mcap", topic="/CAM_FRONT")
    library = RecordingLibrary(root)

    RecordingIndexer(
        library,
        tmp_path / "store" / "index.sqlite",
        _VERSION,
        CrashingExecutor,
        cores=3,
        settle_s=0,
    ).run(rescan_s=None)

    assert _thumbnails(_catalog(library, tmp_path)) == {
        "a.mcap": "a.mcap-12.jpg",
        "b.mcap": "b.mcap-12.jpg",
        "killer.mcap": None,
    }


def test_recording_indexer_retries_an_unreadable_recording_after_a_restart(
    tmp_path: Path, made: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    library = RecordingLibrary(root)

    def fail_read(*_args) -> str:
        raise OSError("input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(scanner_module, "fingerprint_stream", fail_read)
        _index(library, tmp_path)
    assert made == []

    _index(library, tmp_path)

    assert made == ["example.mcap"]


@pytest.mark.usefixtures("made")
def test_recording_indexer_tells_recordings_with_the_same_summary_apart(
    tmp_path: Path,
) -> None:
    root = tmp_path / "recordings"
    _write(root / "original.mcap", payload=b"original")
    _write(root / "blurred.mcap", payload=b"blurred")
    library = RecordingLibrary(root)

    _index(library, tmp_path)

    assert _thumbnails(_catalog(library, tmp_path)) == {
        "blurred.mcap": "blurred.mcap-12.jpg",
        "original.mcap": "original.mcap-12.jpg",
    }


def test_recording_indexer_indexes_a_selected_file_with_an_upper_case_suffix(
    tmp_path: Path, made: list[str]
) -> None:
    recording = _write(tmp_path / "recordings" / "EXAMPLE.MCAP")

    _index(RecordingLibrary.from_paths((recording,)), tmp_path)

    assert made == ["EXAMPLE.MCAP"]


def test_catalog_index_counts_an_unreadable_recording_as_done(
    tmp_path: Path, made: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "recordings"
    root.mkdir()
    (root / "example.mcap").write_bytes(b"not an MCAP")
    library = RecordingLibrary(root)

    _index(library, tmp_path)
    catalog = _catalog(library, tmp_path)

    assert "without a readable summary: 1" in capsys.readouterr().out
    assert [recording["id"] for recording in catalog["recordings"]] == ["example.mcap"]
    assert "indexing" not in catalog
    assert made == []


def test_catalog_index_deleted_while_serving_still_lists_recordings(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    library = RecordingLibrary(root)
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")
    shutil.rmtree(tmp_path / "store")

    catalog = create_catalog(library, index)

    assert [recording["id"] for recording in catalog["recordings"]] == ["example.mcap"]
    assert catalog["indexing"] == {"done": 0, "total": 1}  # it is made again


def test_catalog_index_shares_topics_between_requests(tmp_path: Path, made: list[str]) -> None:
    root = tmp_path / "recordings"
    _write(root / "first.mcap")
    library = RecordingLibrary(root)
    _index(library, tmp_path)
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")
    index.read(library.files())
    _write(root / "second.mcap", start_ns=_START_NS + 1)
    _index(library, tmp_path)

    listed, _ = index.read(library.files())

    assert made == ["first.mcap", "second.mcap"]
    assert len({id(recording.topics) for recording in listed.values()}) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="other systems only have valid names")
def test_recording_indexer_skips_a_name_that_is_not_utf8(
    tmp_path: Path, made: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    shutil.copy(root / "example.mcap", os.fsencode(root) + b"/\xe9.mcap")
    (root / "latest.mcap").symlink_to(os.fsdecode(b"\xe9.mcap"))
    library = RecordingLibrary(root)

    _index(library, tmp_path)

    assert made == ["example.mcap"]
    assert _thumbnails(_catalog(library, tmp_path)) == {"example.mcap": "example.mcap-12.jpg"}
    assert "\\udce9.mcap" in caplog.text


def test_catalog_index_without_a_writable_folder_still_lists_recordings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    (tmp_path / "store").write_text("not a directory")
    library = RecordingLibrary(root)

    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")
    index.start(1)
    catalog = create_catalog(library, index)
    index.close()

    assert "Catalog index failed" in capsys.readouterr().out
    assert [recording["id"] for recording in catalog["recordings"]] == ["example.mcap"]
    assert "indexing" not in catalog


@pytest.mark.parametrize(
    ("has_pillow", "has_video", "hint"),
    [
        (False, False, "previews need Pillow"),
        (True, False, "previews of video need ffmpeg"),
        (True, True, ""),
    ],
)
def test_catalog_index_names_missing_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    has_pillow: bool,
    has_video: bool,
    hint: str,
) -> None:
    monkeypatch.setattr(catalog_index_module, "has_pillow", lambda: has_pillow)
    monkeypatch.setattr(catalog_index_module, "has_video_support", lambda: has_video)

    CatalogIndex(RecordingLibrary(tmp_path), tmp_path / "index.sqlite")

    output = capsys.readouterr().out
    assert hint in output if hint else output == ""


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_catalog_index_process_indexes_until_it_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "recordings"
    recording = _write(root / "example.mcap")
    a_minute_ago = time.time() - 60
    os.utime(recording, (a_minute_ago, a_minute_ago))
    library = RecordingLibrary(root)
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")

    def killed_process() -> BaseProcess:
        _wait_until(lambda: index._process is not None and index._process.is_alive())
        process = index._process
        assert process is not None
        process.kill()
        return process

    index.start(1, restart_s=0)
    try:
        killed = killed_process()
        _wait_until(lambda: index._process is not killed)
        _wait_until(lambda: "indexing" not in create_catalog(library, index))
        assert index._process is not None
        if sys.platform == "linux":
            assert os.getpriority(os.PRIO_PROCESS, index._process.pid or 0) == 19
    finally:
        index.close()

    [indexed] = create_catalog(library, index)["recordings"]
    assert indexed["messages"] == 1
    assert not index._process.is_alive()
    assert "stopped unexpectedly" in capsys.readouterr().out


def test_recording_indexer_lists_a_recording_with_an_impossible_time(
    tmp_path: Path, made: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "recordings"
    _write(root / "impossible.mcap", start_ns=2**64 - 1)
    _write(root / "example.mcap")
    library = RecordingLibrary(root)

    _index(library, tmp_path)

    assert sorted(made) == ["example.mcap", "impossible.mcap"]
    recordings = _catalog(library, tmp_path)["recordings"]
    assert [recording["messages"] for recording in recordings] == [1, 1]
    [impossible] = [r for r in recordings if r["id"] == "impossible.mcap"]
    assert "start" not in impossible
    assert "end" not in impossible
    assert [record.getMessage() for record in caplog.records] == [
        f"Has a time after 2262, which the index can't hold: {root / 'impossible.mcap'}"
    ]


def test_recording_indexer_lists_the_real_time_from_the_previews(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    _write(root / "impossible.mcap", start_ns=2**64 - 1)
    library = RecordingLibrary(root)

    _index(library, tmp_path, version=previews_version())

    [recording] = _catalog(library, tmp_path)["recordings"]
    assert recording["start"] == "2554-07-21T23:34:33.709551615Z"
    assert recording["end"] == "2554-07-21T23:34:33.709551615Z"


@pytest.mark.parametrize("is_newer_first", [True, False])
def test_recording_indexer_keeps_what_a_newer_server_made_meanwhile(
    tmp_path: Path, made: list[str], is_newer_first: bool
) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    library = RecordingLibrary(root)

    class OvertakenExecutor(ThreadPoolExecutor):
        """The newer server makes and records its previews before the older one records them."""

        def submit(self, *args, **kwargs) -> Future:
            if is_newer_first:
                _index(library, tmp_path, version=12)
                return super().submit(*args, **kwargs)
            future = super().submit(*args, **kwargs)
            future.result()
            [older] = (tmp_path / "store" / "previews").glob("*/11.zip")
            _index(library, tmp_path, version=12)
            older.unlink()
            return future

    _index(library, tmp_path, version=11, create_executor=lambda: OvertakenExecutor(1))

    assert made == ["example.mcap", "example.mcap"]
    assert _thumbnails(_catalog(library, tmp_path)) == {"example.mcap": "example.mcap-12.jpg"}
    assert [f.name for f in (tmp_path / "store" / "previews").glob("*/*")] == ["12.zip"]


def test_recording_indexer_replaces_a_newer_result_without_its_archive(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    library = RecordingLibrary(root)
    _index(library, tmp_path, version=12)
    [archive] = (tmp_path / "store" / "previews").glob("*/12.zip")
    archive.unlink()

    _index(library, tmp_path, version=11)

    assert made == ["example.mcap", "example.mcap"]
    assert _thumbnails(_catalog(library, tmp_path)) == {"example.mcap": "example.mcap-11.jpg"}


def test_recording_indexer_leaves_a_file_replaced_since_the_scan_for_later(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    recording = _write(root / "current.mcap", topic="/first")
    library = RecordingLibrary(root)

    class RotatingExecutor(ThreadPoolExecutor):
        """Moves the recording away and writes the next one just before the job starts."""

        def submit(self, *args, **kwargs) -> Future:
            recording.rename(root / "rotated.mcap")
            _write(recording, topic="/second")
            return super().submit(*args, **kwargs)

    _index(library, tmp_path, create_executor=lambda: RotatingExecutor(1))
    assert _thumbnails(_catalog(library, tmp_path)) == {"current.mcap": None, "rotated.mcap": None}

    _index(library, tmp_path)
    assert _thumbnails(_catalog(library, tmp_path)) == {
        "current.mcap": "current.mcap-12.jpg",
        "rotated.mcap": "rotated.mcap-12.jpg",
    }
    assert len(made) == 3


def test_recording_indexer_starts_over_after_the_database_was_deleted(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    _write(root / "broken.mcap")
    library = RecordingLibrary(root)
    store = tmp_path / "store"
    deletions = iter([store])

    class DeletingExecutor(ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs) -> None:
            super().shutdown(*args, **kwargs)
            for path in deletions:
                shutil.rmtree(path)

    indexer = RecordingIndexer(
        library, store / "index.sqlite", _VERSION, lambda: DeletingExecutor(1), settle_s=0
    )
    with pytest.raises(FileNotFoundError, match="was deleted"):
        indexer.run(rescan_s=0.01)
    indexer.run(rescan_s=None)

    assert made == ["broken.mcap"] * 2
    assert "indexing" not in _catalog(library, tmp_path)


def test_catalog_index_reads_a_new_database_after_the_old_one_was_deleted(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    recording = _write(root / "a.mcap", topic="/CAM_FRONT")
    library = RecordingLibrary(root)
    _index(library, tmp_path)
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")
    create_catalog(library, index)

    shutil.rmtree(tmp_path / "store")
    recording.unlink()
    _write(root / "b.mcap", topic="/CAM_BACK")
    _index(library, tmp_path)

    [topics] = create_catalog(library, index)["topicSets"]
    assert [topic["name"] for topic in topics] == ["/CAM_BACK"]
    assert made == ["a.mcap", "b.mcap"]


def test_recording_indexer_counts_an_unreadable_file_that_came_back(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    root.mkdir()
    (root / "example.mcap").write_bytes(b"not an MCAP")
    library = RecordingLibrary(root)
    moves = iter(
        (
            lambda: (root / "example.mcap").rename(tmp_path / "away"),
            lambda: (tmp_path / "away").rename(root / "example.mcap"),
        )
    )
    with open_db(tmp_path / "store" / "index.sqlite") as conn:
        scanner_module.scan(root, conn, pymcap_cli_version="test")
        for move in moves:
            move()
            scanner_module.scan(root, conn, pymcap_cli_version="test")

    assert "indexing" not in _catalog(library, tmp_path)
    assert made == []


def test_recording_indexer_gives_up_on_a_file_that_changes_without_a_new_time(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    recording = _write(root / "example.mcap", payload=b"first")
    library = RecordingLibrary(root)
    with open_db(tmp_path / "store" / "index.sqlite") as conn:
        scanner_module.scan(root, conn, pymcap_cli_version="test")
    stat = recording.stat()
    _write(recording, payload=b"other")
    os.utime(recording, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    indexer = RecordingIndexer(
        library,
        tmp_path / "store" / "index.sqlite",
        _VERSION,
        lambda: ThreadPoolExecutor(1),
        settle_s=0,
    )

    for _ in range(4):
        indexer.run(rescan_s=None)

    assert made == ["example.mcap"] * 2
    assert "indexing" not in _catalog(library, tmp_path)


def test_catalog_index_of_a_newer_version_still_lists_recordings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "recordings"
    _write(root / "example.mcap")
    library = RecordingLibrary(root)
    db_path = tmp_path / "store" / "index.sqlite"
    CatalogIndex(library, db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA user_version = 9999")

    catalog = create_catalog(library, CatalogIndex(library, db_path))

    assert [recording["id"] for recording in catalog["recordings"]] == ["example.mcap"]
    assert "indexing" not in catalog
    assert "update pymcap-cli" in capsys.readouterr().out


@pytest.mark.parametrize("is_selected", [False, True])
def test_catalog_index_lists_the_files_of_a_bag_as_one_recording(
    tmp_path: Path, made: list[str], is_selected: bool
) -> None:
    root = tmp_path / "recordings"
    bag = root / "runs" / "scene.1"
    second = _write(bag / "scene.1_1.mcap", topic="/imu", start_ns=_START_NS + 60 * 10**9)
    _write(root / "tail.mcap", payload=b"tail")
    library = (
        RecordingLibrary.from_paths((bag, root / "tail.mcap"))
        if is_selected
        else RecordingLibrary(root)
    )
    if is_selected:
        library.root = root  # the same as in the folder, to compare the same names
    _index(library, tmp_path)
    first = _write(bag / "scene.1_0.mcap")

    # The first file isn't indexed yet, so the recording has what is known of the second one.
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")
    catalog = create_catalog(library, index)
    listed = catalog["recordings"][0]
    assert listed["details"] == "details/runs/scene.1"
    assert catalog["indexing"] == {"done": 1, "total": 2}
    assert (listed["messages"], listed["start"]) == (1, "2023-11-14T22:14:20.000000000Z")

    _index(library, tmp_path)
    catalog = create_catalog(library, index)
    assert "indexing" not in catalog
    assert catalog["recordings"][0] == {
        "id": "runs/scene.1",
        "name": "scene.1",
        "dataset": "runs",
        "source": {
            "type": "remote-file",
            "url": "files/runs/scene.1/scene.1_0.mcap",
            "urls": ["files/runs/scene.1/scene.1_0.mcap", "files/runs/scene.1/scene.1_1.mcap"],
        },
        "size": first.stat().st_size + second.stat().st_size,
        "messages": 2,
        "start": "2023-11-14T22:13:20.000000000Z",
        "end": "2023-11-14T22:14:20.000000000Z",
        "thumbnail": f"scene.1_0.mcap-{_VERSION}.jpg",
        "topicSet": 0,
        "details": catalog["recordings"][0]["details"],
    }
    assert catalog["topicSets"][0] == [
        {"name": "/LIDAR_TOP", "schema": "example/Raw"},
        {"name": "/imu", "schema": "example/Raw"},
    ]
    assert sorted(made) == ["scene.1_0.mcap", "scene.1_1.mcap", "tail.mcap"]

    assert re.fullmatch(
        r"details/runs/scene\.1\?v=[0-9a-f]{8}", catalog["recordings"][0]["details"]
    )

    # Merged once, and not again for each request
    files = library.files()
    assert index.read(files)[0]["runs/scene.1"] is index.read(files)[0]["runs/scene.1"]


def test_catalog_index_names_a_bag_with_one_file_after_its_folder(
    tmp_path: Path, made: list[str]
) -> None:
    _write(tmp_path / "recordings" / "scene" / "scene_0.mcap")
    library = RecordingLibrary(tmp_path / "recordings")
    _index(library, tmp_path)

    (listed,) = _catalog(library, tmp_path)["recordings"]
    assert (listed["id"], listed["name"], listed["messages"]) == ("scene", "scene", 1)
    assert listed["source"] == {"type": "remote-file", "url": "files/scene/scene_0.mcap"}
    assert made == ["scene_0.mcap"]


def test_catalog_index_changes_the_details_url_for_each_file_with_previews(
    tmp_path: Path, made: list[str]
) -> None:
    root = tmp_path / "recordings"
    parts = [
        _write(root / "scene" / f"scene_{split}.mcap", start_ns=_START_NS + split)
        for split in range(5)
    ]
    library = RecordingLibrary(root)
    _index(library, tmp_path)
    before = _catalog(library, tmp_path)["recordings"][0]

    with open_db(tmp_path / "store" / "index.sqlite") as conn:
        fingerprint = lookup_files(conn, [str(parts[4])], "previews")[str(parts[4])].fingerprint
        conn.execute("DELETE FROM derived WHERE file_fingerprint = ?", (fingerprint,))
    after = _catalog(library, tmp_path)["recordings"][0]

    assert len(made) == 5
    assert before.pop("details") != after.pop("details")
    assert before == after


def test_catalog_index_shares_the_topics_of_split_bags(tmp_path: Path, made: list[str]) -> None:
    root = tmp_path / "recordings"
    for number, name in enumerate(("first", "second")):
        _write(root / name / f"{name}_0.mcap", start_ns=_START_NS + number)
        _write(root / name / f"{name}_1.mcap", topic="/imu", start_ns=_START_NS + number)
    library = RecordingLibrary(root)
    _index(library, tmp_path)
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")

    listed, _ = index.read(library.files())

    assert len(made) == 4
    assert listed["first"].topics is listed["second"].topics


def test_create_catalog_opens_a_bag_without_its_empty_file(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    _write(root / "scene" / "scene_0.mcap")
    (root / "scene" / "scene_1.mcap").touch()
    (root / "empty").mkdir()
    (root / "empty" / "empty_0.mcap").touch()

    recordings = _catalog(RecordingLibrary(root), tmp_path)["recordings"]

    assert [recording["source"] for recording in recordings] == [
        {"type": "remote-file", "url": "files/empty/empty_0.mcap"},
        {"type": "remote-file", "url": "files/scene/scene_0.mcap"},
    ]


@pytest.mark.parametrize("name", ["scene", "other.mcap"])
def test_recording_indexer_forgets_a_selected_recording_that_was_deleted(
    tmp_path: Path, made: list[str], name: str
) -> None:
    root = tmp_path / "recordings"
    kept = _write(root / "kept.mcap", payload=b"kept")
    files = {
        "scene": _write(root / "scene" / "scene_0.mcap"),
        "other.mcap": _write(root / "other.mcap", topic="/imu"),
    }
    library = RecordingLibrary.from_paths((kept, root / "scene", root / "other.mcap"))
    _index(library, tmp_path)
    files.pop(name).unlink()
    _index(library, tmp_path)

    with open_db(tmp_path / "store" / "index.sqlite", read_only=True) as conn:
        paths = {path for (path,) in conn.execute("SELECT abs_path FROM current_file")}
    assert len(made) == 3
    assert paths == {str(kept), *map(str, files.values())}
