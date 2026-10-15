"""Check that a diff only touches docstrings (and comments / formatting).

For every Python file that differs between a git reference and the working
tree, both versions are parsed, every docstring is removed, and the two syntax
trees are compared. They must be identical: the code itself did not change.
Any changed file that is not a ``.py`` file is reported as a failure too,
unless it is listed with ``--allow``.

Only parses source code, imports nothing from the library.

Usage::

    python scripts/check_docstring_only_diff.py <git-ref> [paths ...] [--allow PATTERN ...]

Exit code 0 when every changed file is docstring-only, 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove the docstring statement of every module, class and function in ``tree``."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def code_fingerprint(source: str) -> str:
    """Dump of the syntax tree of ``source`` without docstrings (positions ignored)."""
    return ast.dump(_strip_docstrings(ast.parse(source)), include_attributes=False)


def changed_files(ref: str, paths: list[str]) -> list[str]:
    """Files that differ between ``ref`` and the working tree (added files included)."""
    out = subprocess.run(["git", "diff", "--name-only", ref, "--", *paths], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split()
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", *paths], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.split()
    return sorted(set(out) | set(untracked))


def old_source(ref: str, path: str) -> str | None:
    """Content of ``path`` at ``ref`` (``None`` if it did not exist)."""
    result = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    """Compare every changed file and print the ones whose code changed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ref", help="git reference to compare against, e.g. origin/main or HEAD~1")
    parser.add_argument("paths", nargs="*", default=["."], help="limit the check to these paths")
    parser.add_argument("--allow", nargs="*", default=[], help="glob patterns of non-.py files allowed to change")
    args = parser.parse_args(argv)

    failures: list[str] = []
    checked = 0
    for path in changed_files(args.ref, args.paths):
        if not path.endswith(".py"):
            if not any(fnmatch.fnmatch(path, pattern) for pattern in args.allow):
                failures.append(f"{path}: not a Python file")
            continue
        before = old_source(args.ref, path)
        file = ROOT / path
        if before is None or not file.exists():
            failures.append(f"{path}: added or deleted")
            continue
        checked += 1
        if code_fingerprint(before) != code_fingerprint(file.read_text(encoding="utf-8")):
            failures.append(f"{path}: code changed (not only docstrings)")
    for failure in failures:
        print("FAIL", failure)
    print(f"{checked} Python file(s) compared; {len(failures)} problem(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
