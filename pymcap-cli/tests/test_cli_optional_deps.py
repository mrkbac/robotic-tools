"""Tests for optional command dependency handling in the top-level CLI."""

import json
import re
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from importlib import metadata

import pytest
from cyclopts import App, Parameter
from pymcap_cli import cli


@pytest.mark.parametrize(
    ("args", "blocked_modules"),
    [
        pytest.param(
            ["compress", "--help"],
            ["mcap_codec_support", "numpy", "robo_ws_bridge", "segno"],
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


def test_optional_command_stays_unimported_when_its_module_is_installed() -> None:
    command = cli._optional_command(
        "pymcap_cli.cmd.plot_cmd:plot",
        required_module="json",
        message="Plot command requires the 'plot' extra.",
        install_command="uv add 'pymcap-cli[plot]'",
    )

    assert command == "pymcap_cli.cmd.plot_cmd:plot"


def test_optional_command_returns_stub_when_its_module_is_missing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = cli._optional_command(
        "pymcap_cli.cmd.plot_cmd:plot",
        required_module="module_that_is_not_installed",
        message="Plot command requires the 'plot' extra.",
        install_command="uv add 'pymcap-cli[plot]'",
    )

    assert not isinstance(command, str)
    assert command("input.mcap", "/topic.value") == 1
    captured = capsys.readouterr()
    assert "Plot command requires the 'plot' extra." in captured.err
    assert "uv add 'pymcap-cli[plot]'" in captured.err


def _iter_commands(app: App, prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], App]]:
    for name, command in app.resolved_commands().items():
        if not name.startswith("-"):
            yield (*prefix, name), command
            yield from _iter_commands(command, (*prefix, name))


def test_every_registered_command_can_be_imported() -> None:
    commands = dict(_iter_commands(cli.app))

    assert ("info",) in commands
    assert ("bridge", "proxy") in commands
    assert ("index", "scan") in commands
    assert ("msg", "def") in commands
    assert all(command.help for command in commands.values())


def _run_main(*args: str, script_suffix: str = "") -> subprocess.CompletedProcess[str]:
    script = (
        "import sys\n"
        "from pymcap_cli.cli import main\n"
        f"sys.argv = ['pymcap-cli', *{args!r}]\n"
        "try:\n    main()\nexcept SystemExit:\n    pass\n"
        f"{script_suffix}"
    )
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )


@pytest.mark.parametrize("args", [("info", "--help"), ("-v", "info", "missing.mcap")])
def test_command_imports_no_other_command(args: tuple[str, ...]) -> None:
    result = _run_main(
        *args,
        script_suffix=(
            "print(sorted(name for name in sys.modules"
            " if name.startswith('pymcap_cli.cmd.') and not name.startswith('pymcap_cli.cmd._')))"
        ),
    )

    assert result.stdout.splitlines()[-1] == "['pymcap_cli.cmd.info_cmd']"


@pytest.mark.parametrize(
    ("args", "description"),
    [
        (("--help",), "Report statistics about MCAP file(s)."),
        ((), "Report statistics about MCAP file(s)."),
        (("bridge", "--help"), "Call a service advertised by a live"),
        (("--help", "bridge"), "Call a service advertised by a live"),
        (("--", "bridge", "--help"), "Call a service advertised by a live"),
        (("--version", "--help"), "Report statistics about MCAP file(s)."),
        (("bridge",), "Call a service advertised by a live"),
        (("msg", "-h"), "Resolve"),
    ],
)
def test_help_of_command_group_describes_its_commands(
    args: tuple[str, ...], description: str
) -> None:
    assert description in _run_main(*args).stdout


def test_unknown_command_suggests_similar_command() -> None:
    assert 'Did you mean "info"?' in _run_main("inof").stderr
