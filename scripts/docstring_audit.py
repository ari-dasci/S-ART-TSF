"""List the modules, classes and functions of the package that have no docstring.

Only parses the source (``ast``); imports nothing. Used to drive and to check
the documentation work; ``tests/test_docstring_coverage.py`` enforces the
result.

Usage::

    python scripts/docstring_audit.py                 # summary per directory
    python scripts/docstring_audit.py --list [PATH]   # every missing item, with its line
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "s_transformers_lib"


def missing_docstrings(path: Path) -> list[tuple[int, str, str]]:
    """Return ``(line, kind, qualified_name)`` for every undocumented definition in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[int, str, str]] = []
    if not ast.get_docstring(tree):
        out.append((1, "module", path.stem))

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                if not ast.get_docstring(child):
                    kind = "class" if isinstance(child, ast.ClassDef) else "function"
                    out.append((child.lineno, kind, name))
                visit(child, f"{name}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return out


def main() -> None:
    """Print the audit."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", nargs="?", const=str(PACKAGE), default=None)
    args = parser.parse_args()
    files = sorted(PACKAGE.rglob("*.py"))
    if args.list:
        base = Path(args.list).resolve()
        for path in files:
            if base in path.resolve().parents or path.resolve() == base:
                for line, kind, name in missing_docstrings(path):
                    print(f"{path.relative_to(ROOT)}:{line}: {kind} {name}")
        return
    per_dir: Counter = Counter()
    for path in files:
        per_dir[str(path.parent.relative_to(ROOT))] += len(missing_docstrings(path))
    for directory, count in sorted(per_dir.items(), key=lambda kv: -kv[1]):
        if count:
            print(f"{count:4d}  {directory}")
    print(f"total missing: {sum(per_dir.values())}")


if __name__ == "__main__":
    main()
