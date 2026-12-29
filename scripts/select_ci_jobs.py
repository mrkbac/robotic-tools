#!/usr/bin/env python3
"""Select the Test workflow jobs that a pull request needs, from the files it changes.

A changed package selects itself and every workspace package that depends on it, directly or
through other packages. The dependency graph is read from the `pyproject.toml` files. A path that
no rule knows selects everything.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]

LINUX_WHEEL = {"runner": "ubuntu-24.04", "target": "linux-x86_64"}
ALL_WHEELS = [
    LINUX_WHEEL,
    {"runner": "ubuntu-24.04-arm", "target": "linux-aarch64"},
    {"runner": "macos-15-intel", "target": "macos-x86_64"},
    {"runner": "macos-15", "target": "macos-aarch64"},
    {"runner": "windows-2025", "target": "windows-x86_64"},
]
# The linux-x86_64 wheel job also runs the point cloud tests of these packages.
LINUX_WHEEL_PACKAGES = {"pureini", "mcap-codec-support", "pymcap-cli"}
# These packages have a `check_optional_dependencies.py`.
OPTIONAL_DEPENDENCY_PACKAGES = {"mcap-codec-support", "pymcap-cli", "small-mcap"}

# Files that define the Test workflow itself.
CI_FILES = {".github/workflows/test.yaml", "scripts/select_ci_jobs.py"}
# Covered by the Lint workflow or not covered by tests at all.
UNTESTED_FILES = {
    ".gitignore",
    ".pre-commit-config.yaml",
    "LICENSE",
    "_typos.toml",
    "codecov.yml",
}
UNTESTED_DIRS = {".github", "docs", "mcap-web-inspector", "scripts"}
# Files outside a package that the tests of a package read.
EXTRA_TEST_INPUTS = {"scripts/bump.sh": "pymcap-cli"}
# Parts of a package that the packages depending on it never use.
PACKAGE_LOCAL_DIRS = {"benchmarks", "examples", "tests"}


@dataclass(frozen=True)
class Selection:
    packages: list[str]
    wheels: list[dict[str, str]]
    has_optional_dependencies: bool


def read_dependents(root: Path) -> dict[str, set[str]]:
    """Map each workspace package to the packages that directly depend on it."""
    workspace = tomllib.loads((root / "pyproject.toml").read_text())
    members: list[str] = workspace["tool"]["uv"]["workspace"]["members"]
    dependents: dict[str, set[str]] = {member: set() for member in members}
    for member in members:
        pyproject = tomllib.loads((root / member / "pyproject.toml").read_text())
        project = pyproject["project"]
        requirements = [
            *project.get("dependencies", []),
            *(r for extra in project.get("optional-dependencies", {}).values() for r in extra),
            *(r for group in pyproject.get("dependency-groups", {}).values() for r in group),
        ]
        for requirement in requirements:
            # Dependency groups can also hold `{include-group = ...}` tables.
            if not isinstance(requirement, str):
                continue
            match = re.match(r"[A-Za-z0-9._-]+", requirement)
            if match is None:
                continue
            name = re.sub(r"[-_.]+", "-", match[0]).lower()
            if name in dependents and name != member:
                dependents[name].add(member)
    return dependents


def select_all(dependents: dict[str, set[str]]) -> Selection:
    return Selection(sorted(dependents), ALL_WHEELS, has_optional_dependencies=True)


def select_jobs(changed_files: list[str], dependents: dict[str, set[str]]) -> Selection:
    if CI_FILES.intersection(changed_files):
        return select_all(dependents)

    selected: set[str] = set()
    pending: list[str] = []
    needs_all_wheels = False
    for name in changed_files:
        path = Path(name)
        top = path.parts[0]
        if name in EXTRA_TEST_INPUTS:
            selected.add(EXTRA_TEST_INPUTS[name])
        elif top in dependents:
            is_markdown = path.suffix == ".md"
            if top == "pureini" and not is_markdown:
                needs_all_wheels = True
            if is_markdown or path.parts[1] in PACKAGE_LOCAL_DIRS:
                selected.add(top)
            else:
                pending.append(top)
        elif (
            top in UNTESTED_DIRS
            or name in UNTESTED_FILES
            or (len(path.parts) == 1 and path.suffix == ".md")
        ):
            continue
        else:
            pending.extend(dependents)

    visited: set[str] = set()
    while pending:
        package = pending.pop()
        if package not in visited:
            visited.add(package)
            pending.extend(dependents[package])
    selected |= visited

    if needs_all_wheels:
        wheels = ALL_WHEELS
    elif selected & LINUX_WHEEL_PACKAGES:
        wheels = [LINUX_WHEEL]
    else:
        wheels = []
    return Selection(
        packages=sorted(selected),
        wheels=wheels,
        has_optional_dependencies=bool(selected & OPTIONAL_DEPENDENCY_PACKAGES),
    )


def list_changed_files(base: str) -> list[str]:
    # Without rename detection a moved file is listed under its old and its new path.
    output = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [name for name in output.split("\0") if name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Commit to compare HEAD with. Selects everything if unset.")
    parser.add_argument(
        "--linux-wheel-only",
        action="store_true",
        help="Leave out the pureini wheels for other platforms, which need scarce macOS runners.",
    )
    args = parser.parse_args()

    dependents = read_dependents(REPO_ROOT)
    selection = (
        select_jobs(list_changed_files(args.base), dependents)
        if args.base
        else select_all(dependents)
    )
    wheels = selection.wheels
    if args.linux_wheel_only:
        wheels = [wheel for wheel in wheels if wheel == LINUX_WHEEL]
    print(f"packages={json.dumps(selection.packages)}")
    print(f"pureini-wheels={json.dumps(wheels)}")
    print(f"optional-dependencies={json.dumps(selection.has_optional_dependencies)}")


if __name__ == "__main__":
    main()
