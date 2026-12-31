"""Smoke-test the built wheel with the base install and each extra in isolation."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Scenario:
    extra: str | None
    command: tuple[str, ...]


SCENARIOS = (
    Scenario("bridge", ("pymcap-cli", "bridge", "--help")),
    Scenario(
        "bridge-codecs",
        (
            "python",
            "-c",
            "import mcap_codec_support.pointcloud, mcap_codec_support.video, robo_ws_bridge",
        ),
    ),
    Scenario("bridge-proxy", ("pymcap-cli", "bridge", "proxy", "--help")),
    Scenario(
        "bridge",
        (
            "python",
            "-c",
            "import importlib.util; import robo_ws_bridge; "
            "from pymcap_cli.cmd.bridge._webtransport import create_webtransport_listener; "
            "assert importlib.util.find_spec('aiopquic') is None",
        ),
    ),
    Scenario(
        "bridge",
        (
            "python",
            "-c",
            "import importlib.util; import pymcap_cli.cmd.bridge._catalog; "
            "import pymcap_cli.cmd.bridge._tailscale; "
            "from pymcap_cli.exporters.frame_image import has_video_support; "
            "assert importlib.util.find_spec('PIL') is None; "
            "assert not has_video_support()",
        ),
    ),
    Scenario(
        "webtransport",
        (
            "python",
            "-c",
            "import importlib, importlib.util, platform, sys\n"
            "from pymcap_cli.cmd.bridge._webtransport import create_webtransport_listener\n"
            "is_supported = sys.version_info >= (3, 12) and (sys.platform, platform.machine()) in "
            "{('linux', 'x86_64'), ('linux', 'aarch64'), ('darwin', 'arm64')}\n"
            "assert (importlib.util.find_spec('aiopquic') is not None) == is_supported\n"
            "if is_supported:\n"
            "    importlib.import_module('robo_ws_bridge.webtransport')\n",
        ),
    ),
    Scenario("draco", ("python", "-c", "import DracoPy; import mcap_codec_support.pointcloud")),
    Scenario("image", ("pymcap-cli", "export-images", "--help")),
    Scenario(
        "image-search",
        (
            "python",
            "-c",
            "import pymcap_cli.image_search.search; "
            "from pymcap_cli.image_search.model import ImageModel, load_centers; "
            "from pymcap_cli.image_search.space import SIGLIP2_B32; "
            "assert load_centers(SIGLIP2_B32).text.shape == (768,)",
        ),
    ),
    Scenario("plot", ("pymcap-cli", "plot", "--help")),
    Scenario(
        "pointcloud",
        (
            "python",
            "-c",
            "import importlib.util; import pymcap_cli.exporters.pcd_exporter; "
            "assert importlib.util.find_spec('numpy') is None",
        ),
    ),
    Scenario("pointcloud", ("pymcap-cli", "--version")),
    Scenario(
        "video",
        (
            "python",
            "-c",
            "import mcap_codec_support.video.jpeg, portable_ffmpeg, simplejpeg",
        ),
    ),
    Scenario("xxhash", ("pymcap-cli", "index", "--help")),
    Scenario("lite", ("pymcap-cli", "bridge", "--help")),
    Scenario("all", ("pymcap-cli", "--help")),
)

CREATE_MCAP = """
import sys
from pathlib import Path
from small_mcap import McapWriter

with Path(sys.argv[1]).open("wb") as stream:
    writer = McapWriter(stream)
    writer.start(profile="test", library="optional-dependency-smoke")
    writer.finish()
"""


def _requirement(wheel: Path, extra: str | None = None) -> str:
    name = "pymcap-cli" if extra is None else f"pymcap-cli[{extra}]"
    return f"{name} @ {wheel.resolve().as_uri()}"


def _run(wheel: Path, dependency_wheels: tuple[Path, ...], scenario: Scenario) -> None:
    requirement = _requirement(wheel, scenario.extra)
    command = ["uv", "run", "--isolated", "--no-project", "--with", requirement]
    for dependency_wheel in dependency_wheels:
        command.extend(("--with", dependency_wheel.resolve().as_uri()))
    command.extend(scenario.command)
    label = scenario.extra or "base"
    print(f"checking {label}: {' '.join(scenario.command)}", flush=True)
    subprocess.run(command, check=True)


def _run_base_compress(wheel: Path, dependency_wheels: tuple[Path, ...], directory: Path) -> None:
    requirement = _requirement(wheel)
    source = directory / "input.mcap"
    output = directory / "compressed.mcap"
    prefix = ["uv", "run", "--isolated", "--no-project", "--with", requirement]
    for dependency_wheel in dependency_wheels:
        prefix.extend(("--with", dependency_wheel.resolve().as_uri()))

    subprocess.run([*prefix, "python", "-c", CREATE_MCAP, str(source)], check=True)
    subprocess.run(
        [*prefix, "pymcap-cli", "compress", str(source), str(output)],
        check=True,
    )
    if not output.is_file():
        raise RuntimeError("base compress smoke test did not create an output MCAP")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("dependency_wheels", nargs="*", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    wheel: Path = args.wheel
    if not wheel.is_file():
        raise FileNotFoundError(wheel)
    dependency_wheels = tuple(args.dependency_wheels)
    for dependency_wheel in dependency_wheels:
        if not dependency_wheel.is_file():
            raise FileNotFoundError(dependency_wheel)

    with tempfile.TemporaryDirectory() as temp_dir:
        _run_base_compress(wheel, dependency_wheels, Path(temp_dir))
    for scenario in SCENARIOS:
        _run(wheel, dependency_wheels, scenario)


if __name__ == "__main__":
    main()
