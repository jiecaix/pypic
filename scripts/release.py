# /// script
# requires-python = ">=3.10"
# ///
"""Tag the current version and create a repository release."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path


def _run(*cmd: str) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    name = pyproject["project"]["name"]
    version = pyproject["project"]["version"]
    tag = f"v{version}"
    notes_path = Path("CHANGELOG.md")

    lines = notes_path.read_text().splitlines(keepends=True)
    title = f"{name} {version}"
    notes = "".join(lines).rstrip()

    _run("git", "tag", "-a", tag, "-m", f"Release {tag}")
    _run("git", "push", "origin", tag)
    _run(
        "gh",
        "release",
        "create",
        tag,
        "--verify-tag",
        "--title",
        title,
        "--notes",
        notes,
    )


if __name__ == "__main__":
    main()
