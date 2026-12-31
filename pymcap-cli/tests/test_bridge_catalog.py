"""Tests for the Digitalis ``catalog.json`` served next to ``bridge serve``."""

from __future__ import annotations

import gzip
import http.client
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO
from urllib.parse import parse_qs, urljoin, urlsplit

import pytest
from pymcap_cli.cmd.bridge._catalog import CatalogServer, create_catalog, parse_range
from pymcap_cli.cmd.bridge._catalog_index import CatalogIndex, RecordingIndexer
from pymcap_cli.cmd.bridge._catalog_previews import ns_to_rfc3339, previews_version
from pymcap_cli.cmd.bridge._library import RecordingLibrary
from small_mcap import McapWriter

if TYPE_CHECKING:
    from collections.abc import Iterator

_EXPOSED = "Accept-Ranges, Content-Length, Content-Range"


def _write_mcap(path: Path, topic: str, timestamps_ns: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer = McapWriter(stream)
        writer.start()
        writer.add_schema(1, "example/Raw", "text", b"bytes data")
        writer.add_channel(1, topic, "raw", 1)
        for timestamp_ns in timestamps_ns:
            writer.add_message(1, timestamp_ns, b"payload", publish_time=timestamp_ns)
        writer.finish()


def _create_server(tmp_path: Path) -> CatalogServer:
    root = tmp_path / "recordings"
    _write_mcap(root / "example.mcap", "/CAM_FRONT/image_rect_compressed", [1_000_000_005])
    _write_mcap(
        root / "scene" / "run 1" / "example 2.mcap",
        "/LIDAR_TOP",
        [1_700_000_000_000_000_000, 1_700_000_001_500_000_000],
    )
    return CatalogServer(
        RecordingLibrary(root), "127.0.0.1", 0, tmp_path / "index.sqlite", index_cores=1
    )


def _index(root: Path, db_path: Path) -> None:
    RecordingIndexer(
        RecordingLibrary(root),
        db_path,
        previews_version(),
        lambda: ThreadPoolExecutor(1),
        settle_s=0,
    ).run(rescan_s=None)


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[CatalogServer]:
    """A server without its indexing process; the recordings are already indexed."""
    monkeypatch.setattr(CatalogIndex, "start", lambda _self, _cores: None)
    catalog_server = _create_server(tmp_path)
    _index(tmp_path / "recordings", tmp_path / "index.sqlite")
    yield catalog_server
    catalog_server.shutdown()
    catalog_server.server_close()


def _request(
    server: CatalogServer,
    path: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
) -> tuple[http.client.HTTPResponse, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection.request(method, path, headers=headers or {})
    response = connection.getresponse()
    body = response.read()
    connection.close()
    return response, body


def test_ns_to_rfc3339_keeps_nanoseconds() -> None:
    assert ns_to_rfc3339(1_700_000_001_500_000_007) == "2023-11-14T22:13:21.500000007Z"


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("bytes=0-9", (0, 9)),
        ("bytes=5-", (5, 99)),
        ("bytes=90-200", (90, 99)),
        ("bytes=-10", (90, 99)),
        ("bytes=-500", (0, 99)),
        ("", None),
        ("bytes=9-0", None),
        ("bytes=0-1,4-5", None),
        ("items=0-9", None),
    ],
)
def test_parse_range_returns_inclusive_range(header: str, expected: tuple[int, int] | None) -> None:
    assert parse_range(header, 100) == expected


@pytest.mark.parametrize("header", ["bytes=100-", "bytes=-0"])
def test_parse_range_rejects_unsatisfiable(header: str) -> None:
    with pytest.raises(ValueError, match="unsatisfiable"):
        parse_range(header, 100)


def test_catalog_server_serves_v1_catalog(server: CatalogServer, tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    response, body = _request(server, "/catalog.json")

    assert response.status == 200
    assert response.getheader("Access-Control-Allow-Origin") == "*"
    assert json.loads(body) == {
        "version": 1,
        "name": "recordings",
        "topicSets": [
            [{"name": "/CAM_FRONT/image_rect_compressed", "schema": "example/Raw"}],
            [{"name": "/LIDAR_TOP", "schema": "example/Raw"}],
        ],
        "recordings": [
            {
                "id": "example.mcap",
                "name": "example",
                "source": {"type": "remote-file", "url": "files/example.mcap"},
                "size": (root / "example.mcap").stat().st_size,
                "topicSet": 0,
                "details": "details/example.mcap",
                "messages": 1,
                "start": "1970-01-01T00:00:01.000000005Z",
                "end": "1970-01-01T00:00:01.000000005Z",
            },
            {
                "id": "scene/run 1/example 2.mcap",
                "name": "example 2",
                "source": {"type": "remote-file", "url": "files/scene/run%201/example%202.mcap"},
                "size": (root / "scene" / "run 1" / "example 2.mcap").stat().st_size,
                "dataset": "scene",
                "session": "run 1",
                "topicSet": 1,
                "details": "details/scene/run%201/example%202.mcap",
                "messages": 2,
                "start": "2023-11-14T22:13:20.000000000Z",
                "end": "2023-11-14T22:13:21.500000000Z",
            },
        ],
    }


def test_catalog_server_compresses_the_catalog_on_request(server: CatalogServer) -> None:
    _, plain = _request(server, "/catalog.json")
    response, body = _request(server, "/catalog.json", headers={"Accept-Encoding": "gzip, br"})

    assert response.getheader("Content-Encoding") == "gzip"
    assert response.getheader("Vary") == "Accept-Encoding"
    assert gzip.decompress(body) == plain


@pytest.mark.parametrize("accepted", ["identity", "gzip;q=0, identity;q=1", "br, gzip; q=0.0"])
def test_catalog_server_leaves_the_catalog_uncompressed(
    server: CatalogServer, accepted: str
) -> None:
    response, body = _request(server, "/catalog.json", headers={"Accept-Encoding": accepted})

    assert response.getheader("Content-Encoding") is None
    assert json.loads(body)["version"] == 1


@pytest.mark.parametrize(
    ("template", "status"),
    [("*", 304), ("{strong}", 304), ('"other", W/{strong}', 304), ('"other"', 200)],
)
def test_catalog_server_compares_etags_weakly(
    server: CatalogServer, template: str, status: int
) -> None:
    first, _ = _request(server, "/catalog.json")
    strong = (first.getheader("ETag") or "").removeprefix("W/")

    response, _ = _request(
        server, "/catalog.json", headers={"If-None-Match": template.format(strong=strong)}
    )

    assert response.status == status


def test_catalog_server_serves_the_details_of_a_recording(server: CatalogServer) -> None:
    response, body = _request(server, "/details/scene/run%201/example%202.mcap")

    assert response.status == 200
    assert response.getheader("Access-Control-Allow-Origin") == "*"
    assert json.loads(body) == {
        "topics": [{"name": "/LIDAR_TOP", "schema": "example/Raw", "messages": 2}]
    }


def test_catalog_server_has_no_details_of_a_changed_recording(
    server: CatalogServer, tmp_path: Path
) -> None:
    _write_mcap(tmp_path / "recordings" / "example.mcap", "/LIDAR_TOP", [1, 2, 3])

    response, _ = _request(server, "/details/example.mcap")

    assert response.status == 404


@pytest.mark.parametrize("encoding", ["gzip", "identity"])
def test_catalog_server_sends_an_unchanged_catalog_only_once(
    server: CatalogServer, tmp_path: Path, encoding: str
) -> None:
    first, _ = _request(server, "/catalog.json", headers={"Accept-Encoding": "gzip"})
    etag = first.getheader("ETag")
    assert etag is not None
    assert first.getheader("Cache-Control") == "no-cache"
    headers = {"If-None-Match": etag, "Accept-Encoding": encoding}

    unchanged, body = _request(server, "/catalog.json", headers=headers)
    (tmp_path / "recordings" / "example.mcap").unlink()
    changed, _ = _request(server, "/catalog.json", headers=headers)

    assert (unchanged.status, body) == (304, b"")
    assert unchanged.getheader("Access-Control-Allow-Origin") == "*"
    assert unchanged.getheader("ETag") == etag
    assert changed.status == 200


def test_catalog_server_lists_recordings_while_indexing(
    server: CatalogServer, tmp_path: Path
) -> None:
    root = tmp_path / "recordings"
    _write_mcap(root / "new.mcap", "/LIDAR_TOP", [1_700_000_000_000_000_000])

    _, body = _request(server, "/catalog.json")
    _index(root, tmp_path / "index.sqlite")
    _, indexed_body = _request(server, "/catalog.json")

    catalog = json.loads(body)
    assert [recording["id"] for recording in catalog["recordings"]] == [
        "example.mcap",
        "new.mcap",
        "scene/run 1/example 2.mcap",
    ]
    assert ["messages" in recording for recording in catalog["recordings"]] == [True, False, True]
    assert catalog["indexing"] == {"done": 2, "total": 3}
    indexed = json.loads(indexed_body)
    assert all("messages" in recording for recording in indexed["recordings"])
    assert "indexing" not in indexed


def test_catalog_server_relative_url_resolves_to_full_file(
    server: CatalogServer, tmp_path: Path
) -> None:
    catalog_url = f"http://127.0.0.1:{server.port}/catalog.json"
    _, body = _request(server, "/catalog.json")
    source_url = json.loads(body)["recordings"][1]["source"]["url"]

    response, data = _request(server, urlsplit(urljoin(catalog_url, source_url)).path)

    assert response.status == 200
    assert response.getheader("Accept-Ranges") == "bytes"
    assert response.getheader("Content-Length") == str(len(data))
    assert data == (tmp_path / "recordings" / "scene" / "run 1" / "example 2.mcap").read_bytes()


def test_catalog_server_range_request_returns_partial_content(
    server: CatalogServer, tmp_path: Path
) -> None:
    expected = (tmp_path / "recordings" / "example.mcap").read_bytes()

    response, data = _request(server, "/files/example.mcap", headers={"Range": "bytes=8-23"})

    assert response.status == 206
    assert data == expected[8:24]
    assert response.getheader("Content-Range") == f"bytes 8-23/{len(expected)}"
    assert response.getheader("Content-Length") == "16"
    assert response.getheader("Accept-Ranges") == "bytes"
    assert response.getheader("Access-Control-Allow-Origin") == "*"
    assert response.getheader("Access-Control-Expose-Headers") == _EXPOSED


def test_catalog_server_sizes_the_file_it_opened_when_replaced_mid_request(
    server: CatalogServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = tmp_path / "recordings" / "example.mcap"
    original = recording.read_bytes()
    replacement = tmp_path / "replacement.mcap"
    replacement.write_bytes(original * 2)
    open_path = Path.open

    def open_then_replace(path: Path, *args: str) -> BinaryIO:
        file = open_path(path, *args)
        if path == recording:
            replacement.replace(recording)
        return file

    monkeypatch.setattr(Path, "open", open_then_replace)

    response, data = _request(server, "/files/example.mcap")

    assert response.status == 200
    assert response.getheader("Content-Length") == str(len(original))
    assert data == original


def test_catalog_server_rejects_unsatisfiable_range(server: CatalogServer, tmp_path: Path) -> None:
    size = (tmp_path / "recordings" / "example.mcap").stat().st_size

    response, _ = _request(server, "/files/example.mcap", headers={"Range": f"bytes={size}-"})

    assert response.status == 416
    assert response.getheader("Content-Range") == f"bytes */{size}"


def test_catalog_server_answers_range_preflight(server: CatalogServer) -> None:
    response, _ = _request(
        server,
        "/files/example.mcap",
        method="OPTIONS",
        headers={
            "Origin": "https://viewer.example.com",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "range",
        },
    )

    assert response.status == 204
    assert response.getheader("Access-Control-Allow-Origin") == "*"
    assert response.getheader("Access-Control-Allow-Headers") == "Content-Type, Range"
    assert "GET" in (response.getheader("Access-Control-Allow-Methods") or "")


@pytest.mark.parametrize(
    "path",
    [
        "/files/../outside.mcap",
        "/files/%2E%2E/outside.mcap",
        "/files/missing.mcap",
        "/details/../outside.mcap",
        "/details/missing.mcap",
        "/details/scene",
        "/previews/../summary.json",
        "/index.sqlite",
        "/previews/../index.sqlite",
        "/previews/0123456789abcdef0123456789abcdef/12/0/0.jpg",
        f"/previews/0123456789abcdef0123456789abcdef/12/0/{'1' * 300}.jpg",
    ],
)
def test_catalog_server_does_not_serve_unknown_paths(
    server: CatalogServer, tmp_path: Path, path: str
) -> None:
    (tmp_path / "outside.mcap").write_bytes(b"secret")

    response, _ = _request(server, path)

    assert response.status == 404


@pytest.mark.parametrize(
    ("headers", "catalog"),
    [
        ({"Host": "localhost:8767"}, "http://localhost:8767/catalog.json"),
        (
            {
                "Host": "127.0.0.1:8767",
                "X-Forwarded-Host": "example.ts.net",
                "X-Forwarded-Proto": "https",
            },
            "https://example.ts.net/catalog.json",
        ),
    ],
)
def test_catalog_server_root_opens_digitalis_with_the_visited_address(
    server: CatalogServer, headers: dict[str, str], catalog: str
) -> None:
    response, _ = _request(server, "/", headers=headers)

    assert response.status == 302
    url = urlsplit(response.getheader("Location"))
    assert f"{url.scheme}://{url.netloc}{url.path}" == "https://digitalis.marko.im/"
    assert parse_qs(url.query) == {"catalog": [catalog]}


def test_create_catalog_skips_a_link_to_a_file_with_another_suffix(tmp_path: Path) -> None:
    _write_mcap(tmp_path / "example.mcap", "/LIDAR_TOP", [1_700_000_000_000_000_000])
    (tmp_path / "blob").write_bytes(b"")
    (tmp_path / "link.mcap").symlink_to(tmp_path / "blob")
    library = RecordingLibrary(tmp_path)

    catalog = create_catalog(library, CatalogIndex(library, tmp_path / "index.sqlite"))

    assert [recording["id"] for recording in catalog["recordings"]] == ["example.mcap"]


def test_create_catalog_skips_a_recording_deleted_while_serving(tmp_path: Path) -> None:
    kept = tmp_path / "example.mcap"
    deleted = tmp_path / "example 2.mcap"
    _write_mcap(kept, "/LIDAR_TOP", [1_700_000_000_000_000_000])
    _write_mcap(deleted, "/LIDAR_TOP", [1_700_000_000_000_000_000])
    library = RecordingLibrary.from_paths((kept, deleted))
    deleted.unlink()

    catalog = create_catalog(library, CatalogIndex(library, tmp_path / "index.sqlite"))

    assert [recording["id"] for recording in catalog["recordings"]] == ["example.mcap"]


def test_catalog_server_serves_the_files_and_details_of_a_split_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CatalogIndex, "start", lambda _self, _cores: None)
    bag = tmp_path / "recordings" / "scene 1"
    _write_mcap(bag / "scene 1_0.mcap", "/LIDAR_TOP", [1_700_000_000_000_000_000])
    _write_mcap(bag / "scene 1_1.mcap", "/LIDAR_TOP", [1_700_000_001_000_000_000] * 2)
    _index(bag.parent, tmp_path / "index.sqlite")
    server = CatalogServer(
        RecordingLibrary(bag.parent), "127.0.0.1", 0, tmp_path / "index.sqlite", index_cores=1
    )
    try:
        recording = json.loads(_request(server, "/catalog.json")[1])["recordings"][0]
        contents = [_request(server, f"/{url}")[1] for url in recording["source"]["urls"]]
        details = json.loads(_request(server, f"/{recording['details']}")[1])
    finally:
        server.shutdown()
        server.server_close()

    assert contents == [path.read_bytes() for path in sorted(bag.iterdir())]
    assert details == {"topics": [{"name": "/LIDAR_TOP", "schema": "example/Raw", "messages": 3}]}
