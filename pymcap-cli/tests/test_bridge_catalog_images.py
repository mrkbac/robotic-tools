"""Tests for searching the catalog by what the cameras show."""

from __future__ import annotations

import base64
import http.client
import io
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import TYPE_CHECKING
from urllib.parse import urlencode

import numpy as np
import pymcap_cli.cmd.bridge._catalog as catalog_module
import pymcap_cli.cmd.bridge._catalog_images as images_module
import pymcap_cli.cmd.bridge._catalog_index as catalog_index_module
import pytest
from PIL import Image
from pymcap_cli.cmd.bridge._catalog import CatalogServer
from pymcap_cli.cmd.bridge._catalog_images import open_vector_store
from pymcap_cli.cmd.bridge._catalog_index import (
    CatalogIndex,
    IndexPausedError,
    RecordingChangedError,
    RecordingIndexer,
)
from pymcap_cli.cmd.bridge._library import RecordingLibrary
from pymcap_cli.image_search.space import SIGLIP2_B32
from pymcap_cli.index.db import open_db
from pymcap_cli.index.derived import find_abandoned
from pymcap_cli.index.fingerprint import fingerprint_stream
from small_mcap import McapFile, McapWriter

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from pymcap_cli.image_search.model import Device

_START_NS = 1_700_000_000_000_000_000
_SECOND = 1_000_000_000
_COLORS = {"red": 0, "green": 1, "blue": 2}
_SCHEMA = json.dumps({"type": "object"}).encode()


def _color_vector(channels: Sequence[float]) -> NDArray[np.float32]:
    """Points along one of three axes that are far apart in the bits, too."""
    vector = np.zeros(SIGLIP2_B32.dimensions, np.float32)
    for index, strength in enumerate(channels):
        vector[index :: len(channels)] = strength
    return vector / np.linalg.norm(vector)


class _ColorModel:
    """Sees nothing but the average color."""

    device_name = "CPU"
    space = SIGLIP2_B32

    def embed(self, images: Sequence[Image.Image]) -> NDArray[np.float32]:
        colors = [np.asarray(image).reshape(-1, 3).mean(axis=0) - 128 for image in images]
        return np.stack([np.tile(_color_vector(color), (SIGLIP2_B32.crops, 1)) for color in colors])


class _ColorTextModel:
    def embed(self, text: str) -> NDArray[np.float32]:
        return _color_vector([100 if name == text else -100 for name in _COLORS])


def _picture(color: str, stripe: int) -> bytes:
    pixels = np.zeros((90, 160, 3), np.uint8)
    pixels[..., _COLORS[color]] = 255
    pixels[:, stripe * 16 : stripe * 16 + 16] = 255  # so that no two frames look the same
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def _write(
    path: Path,
    frames: dict[str, list[str]],
    *,
    start_ns: int = _START_NS,
    step_ns: int = 20 * _SECOND,
    chunk_size: int = 1,
    use_chunking: bool = True,
) -> None:
    """One picture of the color per step and camera topic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer = McapWriter(stream, chunk_size=chunk_size, use_chunking=use_chunking)
        writer.start()
        writer.add_schema(1, "foxglove.CompressedImage", "jsonschema", _SCHEMA)
        for channel_id, (topic, colors) in enumerate(frames.items(), 1):
            writer.add_channel(channel_id, topic, "json", 1)
            for index, color in enumerate(colors):
                data = base64.b64encode(_picture(color, index)).decode()
                time_ns = start_ns + index * step_ns
                writer.add_message(
                    channel_id,
                    time_ns,
                    json.dumps({"format": "png", "data": data}).encode(),
                    publish_time=time_ns,
                )
        writer.finish()


def _fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return fingerprint_stream(stream, path.stat().st_size)


@pytest.fixture(autouse=True)
def color_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images_module, "_load_image_model", lambda _device, _threads: _ColorModel())
    monkeypatch.setattr(images_module, "TextModel", _ColorTextModel)


def _index(root: Path, store: Path) -> None:
    RecordingIndexer(
        RecordingLibrary(root),
        store / "index.sqlite",
        catalog_index_module.previews_version(),
        lambda: ThreadPoolExecutor(1),
        image_search="cpu",
        settle_s=0,
    ).run(rescan_s=None)


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[CatalogServer]:
    monkeypatch.setattr(CatalogIndex, "start", lambda _self, _cores: None)
    root = tmp_path / "recordings"
    _write(root / "scene 1.mcap", {"/CAM_FRONT": ["red", "blue"], "/CAM_BACK": ["red", "red"]})
    _write(root / "scene-2.mcap", {"/CAM_FRONT": ["green", "green"]})
    _index(root, tmp_path)
    _write(root / "scene-3.mcap", {"/CAM_FRONT": ["blue"]})  # not indexed yet
    server = CatalogServer(
        RecordingLibrary(root),
        "127.0.0.1",
        0,
        tmp_path / "index.sqlite",
        index_cores=1,
        image_search="cpu",
    )
    yield server
    server.shutdown()
    server.server_close()


def _get(server: CatalogServer, path: str) -> tuple[http.client.HTTPResponse, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection.request("GET", path)
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response, body


def test_catalog_server_search_finds_the_moment(server: CatalogServer) -> None:
    _, catalog = _get(server, "/catalog.json")
    url = json.loads(catalog)["search"]["url"]

    response, body = _get(server, f"/{url}?q=blue&limit=1")

    assert response.status == 200
    result = json.loads(body)
    assert (result["searched"], result["total"]) == (2, 3)
    [hit] = result["hits"]
    assert hit["score"] > 0.9
    assert (hit["recording"], hit["topic"], hit["time"]) == (
        "scene 1.mcap",
        "/CAM_FRONT",
        "2023-11-14T22:13:40.000000000Z",
    )


def test_catalog_server_search_links_the_picture_of_a_hit(server: CatalogServer) -> None:
    _, body = _get(server, "/search?q=blue&limit=1")

    response, jpeg = _get(server, "/" + json.loads(body)["hits"][0]["image"])

    assert response.headers["Content-Type"] == "image/jpeg"
    image = Image.open(io.BytesIO(jpeg))
    red, _, blue = image.getpixel((image.width - 5, 5))
    assert blue > 200
    assert red < 50


@pytest.mark.parametrize(
    "query", ["", "q=", "q=%20", "q=red&limit=0", "q=red&limit=x", f"q=red&limit={10**4000}"]
)
def test_catalog_server_search_rejects_bad_queries(server: CatalogServer, query: str) -> None:
    assert _get(server, f"/search?{query}")[0].status == 400


def _post(server: CatalogServer, body: bytes) -> tuple[http.client.HTTPResponse, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection.request("POST", "/search", body, {"Content-Type": "application/json"})
    response = connection.getresponse()
    payload = response.read()
    connection.close()
    return response, payload


def test_catalog_server_search_only_in_the_posted_recordings(server: CatalogServer) -> None:
    """Also with a key that only later versions know."""
    wanted = {"q": "red", "limit": 5, "recordings": ["scene-2.mcap", "gone.mcap"], "later": 1}

    response, body = _post(server, json.dumps(wanted).encode())

    assert response.status == 200
    result = json.loads(body)
    assert {hit["recording"] for hit in result["hits"]} == {"scene-2.mcap"}
    assert (result["searched"], result["total"]) == (1, 1)


def test_catalog_server_search_finds_a_moment_in_a_split_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CatalogIndex, "start", lambda _self, _cores: None)
    root = tmp_path / "recordings"
    _write(root / "scene" / "scene_0.mcap", {"/CAM_FRONT": ["red", "red"]})
    _write(
        root / "scene" / "scene_1.mcap",
        {"/CAM_FRONT": ["green", "blue"]},
        start_ns=_START_NS + 40 * _SECOND,
    )
    _write(root / "other" / "other_0.mcap", {"/CAM_FRONT": ["green"]})
    _index(root, tmp_path)
    _write(root / "other" / "other_1.mcap", {"/CAM_FRONT": ["blue"]})  # not indexed yet
    server = CatalogServer(
        RecordingLibrary(root),
        "127.0.0.1",
        0,
        tmp_path / "index.sqlite",
        index_cores=1,
        image_search="cpu",
    )
    try:
        everywhere = json.loads(_get(server, "/search?q=blue&limit=1")[1])
        wanted = {"q": "red", "limit": 5, "recordings": ["scene"]}
        in_one = json.loads(_post(server, json.dumps(wanted).encode())[1])
        response, _ = _get(server, "/" + everywhere["hits"][0]["image"])
        missing, _ = _get(server, f"/frames/scene?topic=%2FCAM_FRONT&time={_START_NS}")
    finally:
        server.shutdown()
        server.server_close()

    [hit] = everywhere["hits"]
    assert (hit["recording"], hit["time"]) == ("scene", "2023-11-14T22:14:20.000000000Z")
    # A bag counts once all of its files can be searched.
    assert (everywhere["searched"], everywhere["total"]) == (1, 2)
    assert {hit["recording"] for hit in in_one["hits"]} == {"scene"}
    assert (in_one["searched"], in_one["total"]) == (1, 1)
    assert response.headers["Content-Type"] == "image/jpeg"
    assert missing.status == 404


def test_catalog_server_search_posted_without_recordings_searches_all(
    server: CatalogServer,
) -> None:
    _, body = _post(server, b'{"q": "red"}')
    assert json.loads(body) == json.loads(_get(server, "/search?q=red")[1])


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"[]",
        b"{",
        b"{}",
        b'{"q": 1}',
        b'{"q": "\\ud83d"}',
        b'{"q": "red", "recordings": 1}',
        b'{"q": "red", "recordings": ["scene-1.mcap", 1]}',
    ],
)
def test_catalog_server_search_rejects_bad_bodies(server: CatalogServer, body: bytes) -> None:
    assert _post(server, body)[0].status == 400


@pytest.mark.parametrize("length", [str(10**9), "9" * 4500])
def test_catalog_server_search_rejects_huge_bodies(server: CatalogServer, length: str) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection.request("POST", "/search", headers={"Content-Length": length})

    assert connection.getresponse().status == 413
    connection.close()


def test_catalog_server_search_links_another_picture_after_a_file_is_replaced(
    server: CatalogServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Browsers keep the pictures, and the topic and time stay the same."""
    monkeypatch.setattr(catalog_module, "_LISTING_AGE_S", -1)

    def blue_hit() -> dict[str, str]:
        _, body = _get(server, "/search?q=blue&limit=5")
        return next(hit for hit in json.loads(body)["hits"] if hit["recording"] == "scene 1.mcap")

    before = blue_hit()
    _write(tmp_path / "recordings" / "scene 1.mcap", {"/CAM_FRONT": ["green", "blue"]})
    _index(tmp_path / "recordings", tmp_path)

    after = blue_hit()

    assert (after["topic"], after["time"]) == (before["topic"], before["time"])
    assert after["image"] != before["image"]


def test_catalog_server_search_rejects_a_very_long_text(server: CatalogServer) -> None:
    response, _ = _post(server, json.dumps({"q": "a" * 1001}).encode())

    assert response.status == 400


def test_catalog_server_search_answers_when_the_index_is_of_a_newer_version(
    server: CatalogServer, tmp_path: Path
) -> None:
    with closing(sqlite3.connect(tmp_path / "index.sqlite")) as db:
        db.execute("PRAGMA user_version = 9999")

    response, _ = _get(server, "/search?q=red")

    assert response.status == 503


def test_catalog_server_allows_other_sites_to_post(server: CatalogServer) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection.request("OPTIONS", "/search")
    headers = connection.getresponse().headers
    connection.close()
    assert "POST" in headers["Access-Control-Allow-Methods"]
    assert "Content-Type" in headers["Access-Control-Allow-Headers"]


def test_catalog_server_search_reports_a_missing_model(
    server: CatalogServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> None:
        raise RuntimeError("damaged")  # as onnxruntime's errors

    monkeypatch.setattr(images_module, "TextModel", fail)

    assert _get(server, "/search?q=red")[0].status == 503


@pytest.mark.parametrize(
    ("path", "topic", "time"),
    [
        ("scene-2.mcap", "/CAM_FRONT", str(_START_NS + 1)),
        ("scene-2.mcap", "/CAM_BACK", str(_START_NS)),
        ("scene-2.mcap", "/CAM_FRONT", "now"),
        ("../index.sqlite", "/CAM_FRONT", str(_START_NS)),
        ("missing.mcap", "/CAM_FRONT", str(_START_NS)),
    ],
)
def test_catalog_server_does_not_serve_unknown_frames(
    server: CatalogServer, path: str, topic: str, time: str
) -> None:
    query = urlencode({"topic": topic, "time": time})

    assert _get(server, f"/frames/{path}?{query}")[0].status == 404


def test_catalog_server_has_no_search_when_it_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CatalogIndex, "start", lambda _self, _cores: None)
    _write(tmp_path / "recordings" / "scene-1.mcap", {"/CAM_FRONT": ["red"]})
    server = CatalogServer(
        RecordingLibrary(tmp_path / "recordings"),
        "127.0.0.1",
        0,
        tmp_path / "index.sqlite",
        index_cores=1,
    )
    try:
        assert "search" not in json.loads(_get(server, "/catalog.json")[1])
        assert _get(server, "/search?q=red")[0].status == 404
        assert _get(server, "/frames/scene-1.mcap")[0].status == 404
    finally:
        server.shutdown()
        server.server_close()


def test_recording_indexer_embeds_after_all_previews_and_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps: list[tuple[str, str]] = []
    make_previews = catalog_index_module.make_previews
    embed_recording = images_module.embed_recording

    def record_previews(path: Path, *args, **kwargs):
        steps.append(("previews", path.stem))
        return make_previews(path, *args, **kwargs)

    def record_embedding(path: Path, *args):
        steps.append(("image search", path.stem))
        return embed_recording(path, *args)

    monkeypatch.setattr(catalog_index_module, "make_previews", record_previews)
    monkeypatch.setattr(images_module, "embed_recording", record_embedding)
    root = tmp_path / "recordings"
    _write(root / "a.mcap", {"/CAM_FRONT": ["red"]})
    _write(root / "b.mcap", {"/CAM_FRONT": ["blue", "blue"]})

    _index(root, tmp_path)
    _index(root, tmp_path)

    assert [kind for kind, _ in steps] == ["previews"] * 2 + ["image search"] * 2

    (tmp_path / "vectors.sqlite").unlink()
    _index(root, tmp_path)

    assert [kind for kind, _ in steps[4:]] == ["image search"] * 2


def test_recording_indexer_keeps_and_cleans_up_vectors_after_a_lost_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "recordings"
    _write(root / "a.mcap", {"/CAM_FRONT": ["red"]})
    _write(root / "gone.mcap", {"/CAM_FRONT": ["blue"]})
    _index(root, tmp_path)
    before = open_vector_store(tmp_path).recording_ids()
    (root / "gone.mcap").unlink()
    for path in tmp_path.glob("index.sqlite*"):
        path.unlink()

    _index(root, tmp_path)
    assert open_vector_store(tmp_path).recording_ids() == before

    monkeypatch.setattr(catalog_index_module, "_KEEP_ABANDONED_NS", 0)
    _index(root, tmp_path)
    assert open_vector_store(tmp_path).versions().keys() == {_fingerprint(root / "a.mcap")}


def test_recording_indexer_embeds_again_for_a_new_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "recordings"
    _write(root / "a.mcap", {"/CAM_FRONT": ["red"]})
    _index(root, tmp_path)
    before = open_vector_store(tmp_path).recording_ids()
    monkeypatch.setattr(catalog_index_module, "_IMAGE_SEARCH_FORMAT", 2)

    _index(root, tmp_path)

    assert open_vector_store(tmp_path).recording_ids().isdisjoint(before)
    assert min(open_vector_store(tmp_path).versions().values()) >= 20


class _LostGpuModel(_ColorModel):
    device_name = "CUDA"

    def embed(self, _images: Sequence[Image.Image]) -> NDArray[np.float32]:
        raise RuntimeError("out of memory")


@pytest.mark.parametrize(("device", "indexed"), [("auto", 2), ("gpu", 0)])
def test_recording_indexer_blames_no_recording_for_a_lost_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    device: Device,
    indexed: int,
) -> None:
    monkeypatch.setattr(
        images_module,
        "_load_model",
        lambda device, _threads: _ColorModel() if device == "cpu" else _LostGpuModel(),
    )
    worker_model = images_module._WorkerModel(device, 1)
    monkeypatch.setattr(images_module, "_load_image_model", lambda _device, _threads: worker_model)
    root = tmp_path / "recordings"
    _write(root / "a.mcap", {"/CAM_FRONT": ["red"]})
    _write(root / "b.mcap", {"/CAM_FRONT": ["blue"]})

    _index(root, tmp_path)

    assert len(open_vector_store(tmp_path).versions().keys()) == indexed
    assert capsys.readouterr().out.count("out of memory") == 1
    with open_db(tmp_path / "index.sqlite") as conn:
        assert conn.execute("SELECT error FROM derived WHERE error IS NOT NULL").fetchall() == []


def test_image_searcher_does_not_load_its_model_without_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(images_module, "TextModel", None)
    assert images_module.ImageSearcher(tmp_path).search("red", 5, set()) == []


def test_recording_indexer_pauses_image_search_without_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    attempts: list[str] = []

    def fail(_device: str, _threads: int) -> None:
        attempts.append("load")
        raise IndexPausedError("no usable GPU found")

    root = tmp_path / "recordings"
    for name in ("red", "green", "blue"):
        _write(root / f"{name}.mcap", {"/CAM_FRONT": [name]})
    with monkeypatch.context() as context:
        context.setattr(images_module, "_load_image_model", fail)
        _index(root, tmp_path)

    assert attempts == ["load"]
    assert "image search is paused: no usable GPU found" in capsys.readouterr().out

    _index(root, tmp_path)
    assert len(open_vector_store(tmp_path).versions().keys()) == 3


def test_unusable_vector_store_turns_only_image_search_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "recordings"
    _write(root / "scene-1.mcap", {"/CAM_FRONT": ["red"]})
    (tmp_path / "vectors.sqlite").write_bytes(b"not a database" * 100)

    _index(root, tmp_path)
    index = CatalogIndex(RecordingLibrary(root), tmp_path / "index.sqlite", image_search="cpu")

    listed, _ = index.read(RecordingLibrary(root).files())
    assert "thumbnail" in listed["scene-1.mcap"].fields
    assert index.image_searcher is None
    output = capsys.readouterr().out
    assert "image search is paused" in output
    assert "image search can't be used" in output


def test_searchable_topics_leave_out_raw_copies(tmp_path: Path) -> None:
    recording = tmp_path / "scene-1.mcap"
    with recording.open("wb") as stream:
        writer = McapWriter(stream)
        writer.start()
        writer.add_schema(1, "foxglove.CompressedImage", "jsonschema", _SCHEMA)
        writer.add_schema(2, "foxglove.RawImage", "jsonschema", _SCHEMA)
        topics = [
            ("/CAM_FRONT", 2),
            ("/CAM_FRONT/compressed", 1),
            ("/CAM_FRONT_LEFT", 2),
            ("/CAM_BACK", 2),
            ("/CAM_BACK/left", 2),
            ("/CAM_BACK/right", 1),
            ("/CAM_BACK/compressed", 2),
        ]
        for channel_id, (topic, schema_id) in enumerate(topics, 1):
            writer.add_channel(channel_id, topic, "json", schema_id)
            writer.add_message(channel_id, _START_NS, b"{}", publish_time=_START_NS)
        writer.finish()

    with McapFile.open(recording) as opened:
        assert sorted(images_module._searchable_topics(opened)) == [
            "/CAM_BACK",
            "/CAM_BACK/compressed",
            "/CAM_BACK/left",
            "/CAM_BACK/right",
            "/CAM_FRONT/compressed",
            "/CAM_FRONT_LEFT",
        ]


def test_embed_recording_ignores_the_gap_to_a_wrong_time(tmp_path: Path) -> None:
    recording = tmp_path / "scene-1.mcap"
    years = 5 * 365 * 86_400 * _SECOND
    _write(recording, {"/CAM_FRONT": ["red", "blue"]}, step_ns=-years)

    fields = images_module.embed_recording(
        recording, _fingerprint(recording), 1, tmp_path, "cpu", 1
    )

    assert fields["frames"] == 2


@pytest.mark.parametrize("use_chunking", [True, False])
def test_embed_recording_takes_a_frame_every_two_seconds(
    tmp_path: Path, use_chunking: bool
) -> None:
    recording = tmp_path / "scene-1.mcap"
    frames = {"/CAM_FRONT": ["red"] * 10, "/CAM_BACK": ["blue"]}
    _write(recording, frames, step_ns=_SECOND, use_chunking=use_chunking)

    fields = images_module.embed_recording(
        recording, _fingerprint(recording), 1, tmp_path, "cpu", 1
    )

    assert fields == {"frames": 6, "device": "CPU"}


def test_embed_recording_stores_nothing_for_a_replaced_file(tmp_path: Path) -> None:
    recording = tmp_path / "current.mcap"
    _write(recording, {"/CAM_FRONT": ["red"]})

    with pytest.raises(RecordingChangedError):
        images_module.embed_recording(
            recording, "fingerprint of the old file", 1, tmp_path, "cpu", 1
        )

    assert open_vector_store(tmp_path).versions().keys() == set()


def test_recording_indexer_removes_results_long_after_the_last_copy_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "recordings"
    for name in ("gone", "copied", "replaced", "kept"):
        _write(root / f"{name}.mcap", {f"/{name}": ["red"]})
    copy = root / "copy of copied.mcap"
    copy.write_bytes((root / "copied.mcap").read_bytes())
    _index(root, tmp_path)
    kept = {_fingerprint(root / "kept.mcap"), _fingerprint(copy)}
    before = open_vector_store(tmp_path).versions().keys()
    (root / "gone.mcap").unlink()
    (root / "copied.mcap").unlink()
    _write(root / "replaced.mcap", {"/CAM_FRONT": ["blue"]})
    kept.add(_fingerprint(root / "replaced.mcap"))

    _index(root, tmp_path)
    assert open_vector_store(tmp_path).versions().keys() == before | kept

    monkeypatch.setattr(catalog_index_module, "_KEEP_ABANDONED_NS", 0)
    _index(root, tmp_path)
    assert len(before) == 4
    assert open_vector_store(tmp_path).versions().keys() == kept
    assert {path.name for path in (tmp_path / "previews").iterdir()} == kept
    with open_db(tmp_path / "index.sqlite") as conn:
        rows = conn.execute("SELECT DISTINCT file_fingerprint FROM derived").fetchall()
    assert {fingerprint for (fingerprint,) in rows} == kept


def test_find_abandoned_spares_a_file_that_could_not_be_read(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    _write(root / "a.mcap", {"/CAM_FRONT": ["red"]})
    _index(root, tmp_path)
    observe = """INSERT INTO file_observation (file_path_id, size_bytes, mtime_ns, file_fingerprint,
                                               is_deleted, scan_session_id, observed_at_ns)
                 SELECT file_path_id, size_bytes, 0, '', ?, scan_session_id, observed_at_ns
                   FROM file_observation"""
    kind = catalog_index_module.IMAGE_SEARCH_KIND

    with open_db(tmp_path / "index.sqlite") as conn:
        conn.execute(observe, (0,))
        assert find_abandoned(conn, kind, time.time_ns()) == []
        conn.execute(observe, (1,))
        assert find_abandoned(conn, kind, time.time_ns()) == [_fingerprint(root / "a.mcap")]
