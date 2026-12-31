"""Tests for ``pymcap-cli bridge serve`` startup."""

from __future__ import annotations

import asyncio
import sys
from inspect import signature
from typing import TYPE_CHECKING

import pymcap_cli.cmd.bridge._catalog as catalog_module
import pymcap_cli.cmd.bridge._catalog_index as catalog_index_module
import pymcap_cli.cmd.bridge._library as library_module
import pymcap_cli.cmd.bridge._shared as shared_module
import pymcap_cli.cmd.bridge.serve as serve_module
import pytest
from pymcap_cli.cmd.bridge._tailscale import TailscaleError

if TYPE_CHECKING:
    from pathlib import Path

    from pymcap_cli.cmd.bridge._playback_transforms import PlaybackTransformConfig
    from pymcap_cli.core.message_filter import MessageFilterOptions


class _LibraryServer:
    def __init__(
        self,
        library: library_module.RecordingLibrary,
        *,
        host: str,
        port: int,
        message_filter: MessageFilterOptions,
        transform_config: PlaybackTransformConfig,
        speed: float,
        loop: bool,
    ) -> None:
        self.library = library
        self.host = host
        self.port = port
        self.message_filter = message_filter
        self.transform_config = transform_config
        self.speed = speed
        self.loop = loop

    async def start(self) -> None:
        pass

    async def serve_forever(self) -> None:
        pass

    async def stop(self) -> None:
        pass


class _CatalogIndex:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path


class _CatalogServer:
    def __init__(
        self,
        library: library_module.RecordingLibrary,
        host: str,
        port: int,
        db_path: Path,
        *,
        index_cores: int,
        image_search: str | None,
    ) -> None:
        self.index_cores = index_cores
        self.image_search = image_search
        self.library = library
        self.host = host
        self.port = port
        self.index = _CatalogIndex(db_path)
        self.is_closed = False

    def shutdown(self) -> None:
        pass

    def server_close(self) -> None:
        self.is_closed = True


def _patch_library_server(
    monkeypatch: pytest.MonkeyPatch,
) -> list[_LibraryServer]:
    servers: list[_LibraryServer] = []
    monkeypatch.setattr(catalog_module, "CatalogServer", _CatalogServer)

    def create_server(
        library: library_module.RecordingLibrary,
        *,
        host: str,
        port: int,
        message_filter: MessageFilterOptions,
        transform_config: PlaybackTransformConfig,
        speed: float,
        loop: bool,
    ) -> _LibraryServer:
        server = _LibraryServer(
            library,
            host=host,
            port=port,
            message_filter=message_filter,
            transform_config=transform_config,
            speed=speed,
            loop=loop,
        )
        servers.append(server)
        return server

    monkeypatch.setattr(library_module, "RecordingLibraryServer", create_server)
    return servers


def test_serve_loops_by_default() -> None:
    assert signature(serve_module.serve).parameters["loop"].default is True


def test_serve_avoids_the_standard_foxglove_bridge_port_by_default() -> None:
    assert signature(serve_module.serve).parameters["port"].default == 8766


def test_serve_stops_sessions_before_cancelling_serve_forever() -> None:
    is_stopped = False
    was_cancelled_after_stop: bool | None = None

    class LibraryServer:
        async def stop(self) -> None:
            nonlocal is_stopped
            is_stopped = True

    async def serve_forever() -> None:
        nonlocal was_cancelled_after_stop
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            was_cancelled_after_stop = is_stopped
            raise

    async def run() -> None:
        serve_task = asyncio.create_task(serve_forever())
        other_task = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        await serve_module._stop_library_server(
            LibraryServer(),
            (serve_task, other_task),
        )

    asyncio.run(run())
    assert was_cancelled_after_stop is True


def test_serve_single_file_uses_restricted_recording_library(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = tmp_path / "recording.mcap"
    recording.write_bytes(b"not opened during startup")
    servers = _patch_library_server(monkeypatch)
    monkeypatch.setattr(serve_module, "resolve_playback_transform_config", lambda **_kw: None)

    assert serve_module.serve([str(recording)], port=9090, no_browser=True) == 0
    assert servers[0].library.recordings() == (
        library_module.RecordingEntry(
            path="recording.mcap",
            size_bytes=recording.stat().st_size,
        ),
    )


def test_serve_enables_adaptive_quality_for_roscompress_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved_options: list[dict[str, object]] = []
    recording = tmp_path / "recording.mcap"
    recording.write_bytes(b"not opened during startup")

    def resolve_playback_transform_config(**kwargs):
        resolved_options.append(kwargs)

    monkeypatch.setattr(
        serve_module,
        "resolve_playback_transform_config",
        resolve_playback_transform_config,
    )
    _patch_library_server(monkeypatch)

    assert (
        serve_module.serve(
            [str(recording)],
            preset="compress",
            no_browser=True,
        )
        == 0
    )
    assert resolved_options[-1]["adaptive_quality"] is True

    assert (
        serve_module.serve(
            [str(recording)],
            preset="compress",
            adaptive_quality=False,
            no_browser=True,
        )
        == 0
    )
    assert resolved_options[-1]["adaptive_quality"] is False


def test_serve_fast_and_low_presets_scale_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved_options: list[dict[str, object]] = []
    recording = tmp_path / "recording.mcap"
    recording.write_bytes(b"not opened during startup")

    def resolve_playback_transform_config(**kwargs):
        resolved_options.append(kwargs)

    monkeypatch.setattr(
        serve_module,
        "resolve_playback_transform_config",
        resolve_playback_transform_config,
    )
    _patch_library_server(monkeypatch)

    for preset, expected_scale in (("fast", 960), ("low", 480)):
        assert (
            serve_module.serve(
                [str(recording)],
                preset=preset,
                no_browser=True,
            )
            == 0
        )
        options = resolved_options[-1]
        assert options["preset"] == preset
        assert options["image_format"] == "video"
        assert options["scale"] == expected_scale
        assert options["adaptive_quality"] is True

    # An explicit --scale overrides the preset default.
    assert (
        serve_module.serve(
            [str(recording)],
            preset="fast",
            scale=720,
            no_browser=True,
        )
        == 0
    )
    assert resolved_options[-1]["scale"] == 720


_DIGITALIS_LINK = "https://digitalis.marko.im/?catalog=http%3A%2F%2F127.0.0.1%3A9091%2Fcatalog.json"


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, [_DIGITALIS_LINK]),
        ({"host": ""}, [_DIGITALIS_LINK.replace("127.0.0.1", "localhost")]),
        ({"host": "192.168.1.5"}, ["http://192.168.1.5:9090/"]),
        ({"speed": 2.0}, ["http://127.0.0.1:9090/"]),
        ({"loop": False}, ["http://127.0.0.1:9090/"]),
        ({"topic": ["/LIDAR_TOP"]}, ["http://127.0.0.1:9090/"]),
        ({"preset": "decompress"}, ["http://127.0.0.1:9090/"]),
        ({"no_browser": True}, []),
    ],
)
def test_serve_launches_digitalis_unless_options_need_foxglove(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, float | bool | str | list[str]],
    expected: list[str],
) -> None:
    recording = tmp_path / "recording.mcap"
    recording.write_bytes(b"not opened during startup")
    launched: list[str] = []
    _patch_library_server(monkeypatch)
    monkeypatch.setattr(serve_module, "_launch_url", launched.append)

    assert serve_module.serve([str(recording)], port=9090, **options) == 0
    assert launched == expected


def test_serve_launches_digitalis_for_a_split_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bag = tmp_path / "scene"
    bag.mkdir()
    for name in ("scene_0.mcap", "scene_1.mcap"):
        (bag / name).write_bytes(b"not opened during startup")
    (bag / "metadata.yaml").write_text(
        "rosbag2_bagfile_information:\n"
        "  storage_identifier: mcap\n"
        "  relative_file_paths: [scene_0.mcap, scene_1.mcap]\n"
    )
    launched: list[str] = []
    _patch_library_server(monkeypatch)
    monkeypatch.setattr(serve_module, "_launch_url", launched.append)

    assert serve_module.serve([str(tmp_path)], port=9090) == 0
    assert launched == [
        "https://digitalis.marko.im/?catalog=http%3A%2F%2F127.0.0.1%3A9091%2Fcatalog.json"
    ]


def test_serve_launches_foxglove_for_a_bag_that_the_catalog_leaves_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "stored.mcap").write_bytes(b"not opened during startup")
    bag = tmp_path / "scene"
    bag.mkdir()
    (bag / "scene_0.mcap").symlink_to(tmp_path / "stored.mcap")
    launched: list[str] = []
    _patch_library_server(monkeypatch)
    monkeypatch.setattr(serve_module, "_launch_url", launched.append)

    assert serve_module.serve([str(bag)], port=9090) == 0
    assert launched == ["http://127.0.0.1:9090/"]


def test_is_graphical_session_requires_display_on_linux(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert not serve_module._is_graphical_session()

    monkeypatch.setenv("DISPLAY", ":0")
    assert serve_module._is_graphical_session()

    monkeypatch.delenv("DISPLAY")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert serve_module._is_graphical_session()

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("WAYLAND_DISPLAY")
    assert serve_module._is_graphical_session()


def test_launch_url_skips_terminal_only_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(serve_module.webbrowser, "open", opened.append)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    serve_module._launch_url("http://127.0.0.1:9090/")

    assert opened == []


def test_serve_single_file_always_prints_library_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recording = tmp_path / "input.mcap"
    recording.write_bytes(b"not opened during startup")
    monkeypatch.setattr(serve_module, "resolve_playback_transform_config", lambda **_kw: None)
    _patch_library_server(monkeypatch)

    assert serve_module.serve([str(recording)], port=9090, no_browser=True) == 0
    output = capsys.readouterr().out
    assert "http://127.0.0.1:9090/" in output


def test_host_helpers_bind_and_display_all_interfaces() -> None:
    assert serve_module._bind_host("") == "0.0.0.0"  # noqa: S104
    assert serve_module._bind_host("127.0.0.1") == "127.0.0.1"
    assert shared_module._binds_all_interfaces("")
    assert shared_module._binds_all_interfaces("0.0.0.0")  # noqa: S104
    assert shared_module._binds_all_interfaces("::")
    assert not shared_module._binds_all_interfaces("127.0.0.1")

    assert shared_module.display_hosts("127.0.0.1") == ["127.0.0.1"]
    all_hosts = shared_module.display_hosts("")
    assert all_hosts[0] == "localhost"
    assert "0.0.0.0" not in all_hosts  # noqa: S104
    assert all(not host.startswith("127.") for host in all_hosts)
    # IPv4 only: no bracketed/colon IPv6 addresses are advertised.
    assert all(":" not in host for host in all_hosts)


def test_serve_empty_host_binds_all_and_lists_reachable_urls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recording = tmp_path / "input.mcap"
    recording.write_bytes(b"not opened during startup")
    monkeypatch.setattr(serve_module, "resolve_playback_transform_config", lambda **_kw: None)
    servers = _patch_library_server(monkeypatch)
    monkeypatch.setattr(shared_module, "_lan_ip_addresses", lambda: ["192.168.1.50"])

    assert serve_module.serve([str(recording)], host="", port=9090, no_browser=True) == 0
    output = capsys.readouterr().out
    # Empty --host binds every interface.
    assert servers[0].host == "0.0.0.0"  # noqa: S104
    # And advertises a reachable library link for localhost and each LAN IP.
    assert "localhost" in output
    assert "192.168.1.50" in output


def test_serve_prints_digitalis_catalog_link_on_next_port(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recording = tmp_path / "input.mcap"
    recording.write_bytes(b"not opened during startup")
    monkeypatch.setattr(serve_module, "resolve_playback_transform_config", lambda **_kw: None)
    _patch_library_server(monkeypatch)

    assert serve_module.serve([str(recording)], port=9090, no_browser=True) == 0
    output = capsys.readouterr().out
    assert "http://127.0.0.1:9091/catalog.json" in output
    assert (
        "https://digitalis.marko.im/?catalog=http%3A%2F%2F127.0.0.1%3A9091%2Fcatalog.json" in output
    )


@pytest.mark.parametrize(("option", "expected"), [(None, 3), (1, 1)])
def test_serve_limits_the_cores_of_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: int | None, expected: int
) -> None:
    (tmp_path / "example.mcap").write_bytes(b"")
    cores: list[int] = []

    class RecordedCatalogServer(_CatalogServer):
        def __init__(self, *args, index_cores: int, image_search: str | None) -> None:
            super().__init__(*args, index_cores=index_cores, image_search=image_search)
            cores.append(index_cores)

    _patch_library_server(monkeypatch)
    monkeypatch.setattr(catalog_module, "CatalogServer", RecordedCatalogServer)
    monkeypatch.setattr(serve_module, "default_background_cores", lambda: 3)

    assert serve_module.serve([str(tmp_path)], index_cores=option, no_browser=True) == 0
    assert cores == [expected]


@pytest.mark.parametrize(
    ("option", "is_installed", "expected"),
    [("auto", True, "auto"), ("cpu", True, "cpu"), ("off", True, None), ("auto", False, None)],
)
def test_serve_searches_images_if_it_can_and_may(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    is_installed: bool,
    expected: str | None,
) -> None:
    (tmp_path / "example.mcap").write_bytes(b"")
    devices: list[str | None] = []

    class RecordedCatalogServer(_CatalogServer):
        def __init__(self, *args, index_cores: int, image_search: str | None) -> None:
            super().__init__(*args, index_cores=index_cores, image_search=image_search)
            devices.append(image_search)

    _patch_library_server(monkeypatch)
    monkeypatch.setattr(catalog_module, "CatalogServer", RecordedCatalogServer)
    monkeypatch.setattr(catalog_index_module, "has_image_search", lambda: is_installed)

    assert serve_module.serve([str(tmp_path)], image_search=option, no_browser=True) == 0
    assert devices == [expected]


def test_serve_names_the_extra_for_a_requested_image_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "example.mcap").write_bytes(b"")
    monkeypatch.setattr(catalog_index_module, "has_image_search", lambda: False)

    assert serve_module.serve([str(tmp_path)], image_search="gpu", no_browser=True) == 1
    assert "pymcap-cli[bridge,image-search]" in capsys.readouterr().err


def test_serve_keeps_the_index_where_db_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "example.mcap").write_bytes(b"")
    db_paths: list[Path] = []

    class RecordedCatalogServer(_CatalogServer):
        def __init__(self, *args, index_cores: int, image_search: str | None) -> None:
            super().__init__(*args, index_cores=index_cores, image_search=image_search)
            db_paths.append(args[3])

    _patch_library_server(monkeypatch)
    monkeypatch.setattr(catalog_module, "CatalogServer", RecordedCatalogServer)

    db_path = tmp_path / "store" / "index.sqlite"
    assert serve_module.serve([str(tmp_path)], db=db_path, no_browser=True) == 0
    assert db_paths == [db_path]


class _TailscaleServe:
    def __init__(self, target: str) -> None:
        self.target = target
        self.url = "https://recorder.example.ts.net/"
        self.is_running = True

    async def keep_running(self) -> None:
        await asyncio.Event().wait()

    def stop(self) -> None:
        self.is_running = False


@pytest.mark.parametrize(
    ("host", "target"),
    [
        (None, "http://127.0.0.1:9091"),
        ("", "http://localhost:9091"),
        ("::", "http://[::1]:9091"),
        ("192.168.1.50", "http://192.168.1.50:9091"),
    ],
)
def test_serve_tailscale_links_to_the_catalog_until_it_ends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    host: str | None,
    target: str,
) -> None:
    (tmp_path / "example.mcap").write_bytes(b"")
    created: list[_TailscaleServe] = []

    def create(target: str) -> _TailscaleServe:
        created.append(_TailscaleServe(target))
        return created[-1]

    _patch_library_server(monkeypatch)
    monkeypatch.setattr(serve_module, "TailscaleServe", create)

    arguments = {} if host is None else {"host": [host]}
    assert (
        serve_module.serve([str(tmp_path)], port=9090, tailscale=True, no_browser=True, **arguments)
        == 0
    )

    assert [serve.target for serve in created] == [target]
    assert not created[0].is_running
    output = capsys.readouterr().out
    assert "can open the catalog at https://recorder.example.ts.net/\n" in output


def test_serve_tailscale_problem_ends_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "example.mcap").write_bytes(b"")

    def fail(_target: str) -> None:
        raise TailscaleError("Tailscale isn't signed in [test]")

    _patch_library_server(monkeypatch)
    monkeypatch.setattr(serve_module, "TailscaleServe", fail)

    assert serve_module.serve([str(tmp_path)], tailscale=True, no_browser=True) == 1
    captured = capsys.readouterr()
    assert "Error: Tailscale isn't signed in [test]" in captured.err
    assert "Serving" not in captured.out
