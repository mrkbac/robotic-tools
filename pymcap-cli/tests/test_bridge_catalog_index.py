"""Tests for the background index behind the Digitalis catalog."""

from __future__ import annotations

import os
import shutil
import sys
import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING

import pymcap_cli.cmd.bridge._catalog_index as catalog_index_module
import pytest
from pymcap_cli.cmd.bridge._catalog import create_catalog
from pymcap_cli.cmd.bridge._catalog_index import CatalogIndex, RecordingIndexer
from pymcap_cli.cmd.bridge._library import RecordingLibrary
from pymcap_cli.index.db import open_db
from small_mcap import McapWriter

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from pymcap_cli.index.derived import JsonValue

_START_NS = 1_700_000_000_000_000_000
_VERSION = 12


def _write(path: Path, *, topic: str = "/LIDAR_TOP", start_ns: int = _START_NS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer = McapWriter(stream)
        writer.start()
        writer.add_schema(1, "example/Raw", "text", b"bytes data")
        writer.add_channel(1, topic, "raw", 1)
        writer.add_message(1, start_ns, b"payload", publish_time=start_ns)
        writer.finish()
    return path


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the recordings that previews were made of, instead of making them."""
    names: list[str] = []

    def make_previews(
        path: Path, fingerprint: str, version: int, store: Path
    ) -> dict[str, JsonValue]:
        names.append(path.name)
        if "broken" in path.name:
            raise ValueError("no chunks")
        catalog_index_module.previews_dir(store, fingerprint, version).mkdir(
            parents=True, exist_ok=True
        )
        return {"thumbnail": f"{path.name}-{version}.jpg"}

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

    assert "topics" not in outdated["recordings"][0]
    assert outdated["indexing"] == {"done": 0, "total": 1}
    assert made == ["example.mcap", "example.mcap"]
    [indexed] = _catalog(library, tmp_path)["recordings"]
    assert [topic["name"] for topic in indexed["topics"]] == ["/CAM_FRONT_LEFT"]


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


def test_recording_indexer_continues_after_a_worker_process_dies(
    tmp_path: Path, made: list[str]
) -> None:
    class BrokenExecutor(ThreadPoolExecutor):
        def submit(self, *_args, **_kwargs) -> Future:
            future: Future = Future()
            future.set_exception(BrokenProcessPool("a worker died"))
            return future

    root = tmp_path / "recordings"
    _write(root / "first.mcap", start_ns=_START_NS + 1)
    _write(root / "example.mcap")
    library = RecordingLibrary(root)
    executors = [ThreadPoolExecutor(1), BrokenExecutor(1)]

    _index(library, tmp_path, create_executor=executors.pop)

    assert made == ["example.mcap"]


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


def test_catalog_index_process_indexes_until_it_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    root = tmp_path / "recordings"
    recording = _write(root / "example.mcap")
    a_minute_ago = time.time() - 60
    os.utime(recording, (a_minute_ago, a_minute_ago))
    library = RecordingLibrary(root)
    index = CatalogIndex(library, tmp_path / "store" / "index.sqlite")

    index.start(1)
    assert index._process is not None
    try:
        deadline = time.monotonic() + 30
        while "indexing" in create_catalog(library, index) and time.monotonic() < deadline:
            time.sleep(0.05)
        if sys.platform == "linux":
            assert os.getpriority(os.PRIO_PROCESS, index._process.pid or 0) == 19
    finally:
        index.close()

    [indexed] = create_catalog(library, index)["recordings"]
    assert indexed["messages"] == 1
    assert not index._process.is_alive()
