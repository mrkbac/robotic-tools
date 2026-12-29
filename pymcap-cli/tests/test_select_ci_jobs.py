"""Tests for the Test workflow job selection in scripts/select_ci_jobs.py."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SELECT_SCRIPT = Path(__file__).parents[2] / "scripts" / "select_ci_jobs.py"

# Each package with its `[project]` dependencies, extras, and dependency groups.
WORKSPACE = {
    "ros-parser": "",
    "small-mcap": "",
    "pureini": "",
    "robo-ws-bridge": "",
    "mcap-ros2-support-fast": (
        'dependencies = ["ros-parser>=0.8"]\n[dependency-groups]\ndev = ["Small_MCAP"]\n'
    ),
    "mcap-codec-support": '[project.optional-dependencies]\npointcloud = ["pureini>=0.10.0"]\n',
    "pymcap-cli": (
        'dependencies = ["small-mcap[compression]>=0.17"]\n'
        "[project.optional-dependencies]\n"
        'video = ["mcap-codec-support[video]>=0.19"]\n'
    ),
}
ALL_WHEELS = ["linux-x86_64", "linux-aarch64", "macos-x86_64", "macos-aarch64", "windows-x86_64"]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _commit(repo: Path) -> None:
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        "change",
    )


def _write(repo: Path, name: str, content: str) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _select(repo: Path, *args: str) -> tuple[list[str], list[str], bool]:
    output = subprocess.run(
        [sys.executable, "scripts/select_ci_jobs.py", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    values = {
        key: json.loads(value)
        for key, value in (line.split("=", 1) for line in output.splitlines())
    }
    wheels = [wheel["target"] for wheel in values["pureini-wheels"]]
    return values["packages"], wheels, values["optional-dependencies"]


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    members = ", ".join(f'"{name}"' for name in WORKSPACE)
    _write(tmp_path, "pyproject.toml", f"[tool.uv.workspace]\nmembers = [{members}]\n")
    for name, dependencies in WORKSPACE.items():
        _write(tmp_path, f"{name}/pyproject.toml", f'[project]\nname = "{name}"\n{dependencies}')
    (tmp_path / "scripts").mkdir()
    shutil.copy(SELECT_SCRIPT, tmp_path / "scripts")
    _git(tmp_path, "init")
    _commit(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("changed_files", "packages", "wheels", "has_optional_dependencies"),
    [
        pytest.param(
            ["CHANGELOG.md", "docs/guide.md", ".github/workflows/lint.yaml"],
            [],
            [],
            False,
            id="docs_only",
        ),
        pytest.param(
            ["robo-ws-bridge/src/server.py"], ["robo-ws-bridge"], [], False, id="no_dependents"
        ),
        pytest.param(
            ["small-mcap/src/reader.py"],
            ["mcap-ros2-support-fast", "pymcap-cli", "small-mcap"],
            ["linux-x86_64"],
            True,
            id="direct_dependents",
        ),
        pytest.param(
            ["pureini/src/cloudini_c.cpp"],
            ["mcap-codec-support", "pureini", "pymcap-cli"],
            ALL_WHEELS,
            True,
            id="transitive_dependents_and_all_wheels",
        ),
        pytest.param(
            ["pureini/tests/test_header.py"], ["pureini"], ALL_WHEELS, False, id="pureini_tests"
        ),
        pytest.param(["pureini/README.md"], ["pureini"], ["linux-x86_64"], False, id="readme"),
        pytest.param(
            ["small-mcap/tests/test_reader.py"], ["small-mcap"], [], True, id="tests_only"
        ),
        pytest.param(["scripts/bump.sh"], ["pymcap-cli"], ["linux-x86_64"], True, id="bump_script"),
        pytest.param(["uv.lock"], sorted(WORKSPACE), ["linux-x86_64"], True, id="lockfile"),
        pytest.param(["new_file.cfg"], sorted(WORKSPACE), ["linux-x86_64"], True, id="unknown"),
        pytest.param(
            ["docs/guide.md", ".github/workflows/test.yaml"],
            sorted(WORKSPACE),
            ALL_WHEELS,
            True,
            id="test_workflow",
        ),
    ],
)
def test_select_ci_jobs_changed_files(
    repo: Path,
    changed_files: list[str],
    packages: list[str],
    wheels: list[str],
    has_optional_dependencies: bool,
) -> None:
    for name in changed_files:
        _write(repo, name, "changed\n")
    _commit(repo)

    assert _select(repo, "--base", "HEAD^1") == (packages, wheels, has_optional_dependencies)


def test_select_ci_jobs_linux_wheel_only_keeps_everything_else(repo: Path) -> None:
    assert _select(repo) == (sorted(WORKSPACE), ALL_WHEELS, True)
    assert _select(repo, "--linux-wheel-only") == (sorted(WORKSPACE), ["linux-x86_64"], True)


def test_select_ci_jobs_moved_file_selects_both_packages(repo: Path) -> None:
    _write(repo, "ros-parser/src/helper.py", "value = 1\n" * 20)
    _commit(repo)
    (repo / "robo-ws-bridge" / "src").mkdir()
    _git(repo, "mv", "ros-parser/src/helper.py", "robo-ws-bridge/src/helper.py")
    _commit(repo)

    packages, _, _ = _select(repo, "--base", "HEAD^1")

    assert packages == ["mcap-ros2-support-fast", "robo-ws-bridge", "ros-parser"]


def test_select_ci_jobs_without_base_selects_everything(repo: Path) -> None:
    assert _select(repo, "--base", "") == (sorted(WORKSPACE), ALL_WHEELS, True)
