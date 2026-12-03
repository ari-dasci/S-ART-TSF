"""Packaging guard: every tracked file of the package must reach the wheel.

hatchling builds the wheel from ``art_tsf/`` but honours ``.gitignore``. An
unanchored ``data/`` rule once matched ``art_tsf/data/`` and the published wheel
would have lacked the module (``import art_tsf.models.patchtst`` failed). The
test needs a git checkout; it is skipped elsewhere (e.g. in an sdist).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        input=stdin,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def tracked_package_files() -> list[str]:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    listed = _git("ls-files", "art_tsf")
    if listed.returncode != 0 or not listed.stdout.strip():
        pytest.skip("not a git checkout of the repository")
    return listed.stdout.splitlines()


def test_no_tracked_package_file_is_gitignored(tracked_package_files):
    result = _git("check-ignore", "--no-index", "--verbose", "--stdin", stdin="\n".join(tracked_package_files))
    # Exit code 1 means no path is ignored.
    assert result.returncode == 1, (
        "These package files are matched by .gitignore and would be left out of the "
        "wheel (anchor the rule, e.g. '/data/'):\n" + result.stdout
    )


def _field(path: str, pattern: str) -> str:
    match = re.search(pattern, (REPO_ROOT / path).read_text(encoding="utf-8"), re.MULTILINE)
    assert match, f"no version found in {path}"
    return match.group(1)


def test_version_is_the_same_everywhere():
    """pyproject.toml, art_tsf.__version__ and CITATION.cff name the same release."""
    versions = {
        "pyproject.toml": _field("pyproject.toml", r'^version = "([^"]+)"'),
        "art_tsf/__init__.py": _field("art_tsf/__init__.py", r'^__version__ = "([^"]+)"'),
        "CITATION.cff": _field("CITATION.cff", r'^version: "([^"]+)"'),
    }
    assert len(set(versions.values())) == 1, versions
