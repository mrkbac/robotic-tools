"""Tests for optional command dependency handling in the top-level CLI."""

import json
import re
import subprocess
import sys
import textwrap
from importlib import metadata
from types import SimpleNamespace

import pytest
from cyclopts import App, Parameter
from pymcap_cli import cli


@pytest.mark.parametrize(
    ("args", "blocked_modules"),
    [
        pytest.param(
            ["compress", "--help"],
            ["mcap_codec_support", "numpy", "robo_ws_bridge"],
            id="base-compress",
        ),
        pytest.param(
            ["bridge", "--help"],
            ["mcap_codec_support", "numpy"],
            id="bridge-without-codecs",
        ),
        pytest.param(
            ["bridge", "proxy", "--help"],
            ["aiopquic", "cryptography"],
            id="bridge-proxy-without-webtransport",
        ),
        pytest.param(
            ["bridge", "serve", "--help"],
            ["aiopquic", "cryptography"],
            id="bridge-serve-without-webtransport",
        ),
    ],
)
def test_command_help_does_not_import_unrelated_optional_dependencies(
    args: list[str], blocked_modules: list[str]
) -> None:
    script = (
        textwrap.dedent(
            """
        import importlib.abc
        import sys

        class BlockOptionalModules(importlib.abc.MetaPathFinder):
            blocked = __BLOCKED_MODULES__

            def find_spec(self, fullname, path=None, target=None):
                if any(
                    fullname == name or fullname.startswith(f"{name}.")
                    for name in self.blocked
                ):
                    root_name = fullname.partition(".")[0]
                    raise ModuleNotFoundError(
                        f"No module named '{root_name}'", name=root_name
                    )
                return None

        sys.meta_path.insert(0, BlockOptionalModules())

        from pymcap_cli.cli import app

        app(__ARGS__)
        """
        )
        .replace("__BLOCKED_MODULES__", repr(blocked_modules))
        .replace("__ARGS__", json.dumps(args))
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert f"pymcap-cli {args[0]}" in result.stdout


@pytest.mark.parametrize(
    ("args", "removed_command"),
    [
        (["--help"], "export-parquet"),
        (["index", "--help"], "serve"),
    ],
)
def test_removed_command_is_not_registered(
    args: list[str],
    removed_command: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.app(args)

    captured = capsys.readouterr()
    assert exc_info.value.code == 0
    assert removed_command not in captured.out + captured.err


def test_cyclopts_dependency_excludes_untested_major_version() -> None:
    requirements = metadata.requires("pymcap-cli") or []

    cyclopts = [r for r in requirements if r.startswith("cyclopts")]
    assert len(cyclopts) == 1
    assert "<5" in cyclopts[0]


def test_ros_parser_dependency_requires_stream_modifier_api() -> None:
    requirements = metadata.requires("pymcap-cli") or []

    assert "ros-parser>=0.8.0" in requirements


def test_bridge_dependency_requires_server_endpoint_api() -> None:
    requirements = metadata.requires("pymcap-cli") or []

    floors = [
        match
        for requirement in requirements
        if (
            match := re.fullmatch(
                r"robo-ws-bridge>=(\d+)\.(\d+)\.\d+ ; extra == 'bridge'", requirement
            )
        )
    ]
    assert len(floors) == 1
    assert (int(floors[0][1]), int(floors[0][2])) >= (0, 13)


def test_webtransport_extra_keeps_native_quic_out_of_bridge() -> None:
    requirements = metadata.requires("pymcap-cli") or []

    assert "pymcap-cli[bridge] ; extra == 'webtransport'" in requirements
    assert "robo-ws-bridge[webtransport] ; extra == 'webtransport'" in requirements
    assert not any(
        "robo-ws-bridge[webtransport]" in r and "extra == 'bridge'" in r for r in requirements
    )


def test_bridge_codecs_extra_composes_bridge_video_and_pointcloud() -> None:
    requirements = metadata.requires("pymcap-cli") or []

    assert "pymcap-cli[bridge,pointcloud,video] ; extra == 'bridge-codecs'" in requirements
    assert "pymcap-cli[bridge-codecs] ; extra == 'bridge-proxy'" in requirements


def test_pointcloud_extra_requires_native_codec_release() -> None:
    requirements = metadata.requires("pymcap-cli") or []
    codec_version = metadata.version("mcap-codec-support")

    assert (
        f"mcap-codec-support[pointcloud]>={codec_version} ; extra == 'pointcloud'" in requirements
    )


def test_unavailable_command_accepts_command_args(capsys) -> None:
    app = App(default_parameter=Parameter(negative_iterable=""))
    app.command(name="video")(
        cli._unavailable_command(
            "video",
            message="Video command requires the 'video' extra.",
            install_command="uv add 'pymcap-cli[video]'",
        )
    )

    with pytest.raises(SystemExit) as exc_info:
        app(["video", "input.mcap", "--topic", "/camera/front", "-o", "out"])

    captured = capsys.readouterr()
    assert exc_info.value.code == 1
    assert "Video command requires the 'video' extra." in captured.err
    assert "uv add 'pymcap-cli[video]'" in captured.err


def test_load_optional_command_returns_command_when_import_succeeds(monkeypatch) -> None:
    def command() -> int:
        return 7

    def fake_import_module(module_name: str) -> SimpleNamespace:
        assert module_name == "pymcap_cli.cmd.fake_cmd"
        return SimpleNamespace(fake=command)

    monkeypatch.setattr(cli.importlib, "import_module", fake_import_module)

    loaded = cli._load_optional_command(
        "pymcap_cli.cmd.fake_cmd",
        "fake",
        expected_missing_modules=("missing_dep",),
        message="Fake command requires an extra.",
        install_command="uv add 'pymcap-cli[fake]'",
    )

    assert loaded() == 7


def test_load_optional_command_returns_stub_for_expected_missing_module(
    monkeypatch, capsys
) -> None:
    def fake_import_module(_module_name: str) -> SimpleNamespace:
        raise ModuleNotFoundError("No module named 'plotly.graph_objects'", name="plotly")

    monkeypatch.setattr(cli.importlib, "import_module", fake_import_module)

    loaded = cli._load_optional_command(
        "pymcap_cli.cmd.plot_cmd",
        "plot",
        expected_missing_modules=("plotly",),
        message="Plot command requires the 'plot' extra.",
        install_command="uv add 'pymcap-cli[plot]'",
    )

    assert loaded("input.mcap", "/topic.value") == 1
    captured = capsys.readouterr()
    assert "Plot command requires the 'plot' extra." in captured.err
    assert "uv add 'pymcap-cli[plot]'" in captured.err


def test_load_optional_command_reraises_unexpected_missing_module(monkeypatch) -> None:
    def fake_import_module(_module_name: str) -> SimpleNamespace:
        raise ModuleNotFoundError(
            "No module named 'pymcap_cli.internal'",
            name="pymcap_cli.internal",
        )

    monkeypatch.setattr(cli.importlib, "import_module", fake_import_module)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        cli._load_optional_command(
            "pymcap_cli.cmd.plot_cmd",
            "plot",
            expected_missing_modules=("plotly",),
            message="Plot command requires the 'plot' extra.",
            install_command="uv add 'pymcap-cli[plot]'",
        )

    assert exc_info.value.name == "pymcap_cli.internal"
