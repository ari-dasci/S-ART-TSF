"""Every module, class and function of the package is documented.

Zero tolerance, no exception list: the package reached full coverage, so any
new undocumented definition is a regression. Only the source is parsed (no
import), so the test is fast and independent of optional dependencies.

Rules:

* every module, class and function (public, private, nested and dunder) has a docstring;
* every ``forward`` that takes arguments documents them in an ``Args:`` section;
* docstrings use Google style (the API reference is rendered with it), so the
  numpy-style ``Parameters`` / ``-----`` sections are not allowed.
"""

import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "s_transformers_lib"
FILES = sorted(PACKAGE.rglob("*.py"))
NUMPY_SECTION = re.compile(r"^\s*(Parameters|Returns|Raises|Attributes|Examples|Yields|Notes)\s*\n\s*-{3,}", re.M)


def _definitions():
    """Yield ``(path, node, qualified_name)`` for every module, class and function."""
    for path in FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        yield path, tree, "<module>"

        def visit(node, prefix):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{prefix}{child.name}"
                    yield child, name
                    yield from visit(child, f"{name}.")
                else:
                    yield from visit(child, prefix)

        for node, name in visit(tree, ""):
            yield path, node, name


def _where(path, node, name):
    """``file:line name`` for error messages."""
    return f"{path.relative_to(PACKAGE.parent)}:{getattr(node, 'lineno', 1)} {name}"


def test_package_is_parsed():
    """Sanity check: the package has many files and definitions."""
    assert len(FILES) > 100


def test_every_definition_has_a_docstring():
    """Modules, classes and functions (including private, nested and dunder) are documented."""
    missing = [_where(p, n, q) for p, n, q in _definitions() if not ast.get_docstring(n)]
    assert not missing, "Missing docstrings (run scripts/docstring_audit.py):\n" + "\n".join(missing)


def test_forward_methods_document_their_arguments():
    """Every ``forward`` with arguments has an ``Args:`` section."""
    offenders = []
    for path, node, name in _definitions():
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward":
            args = [a.arg for a in node.args.args + node.args.kwonlyargs if a.arg not in ("self", "ctx")]
            if (args or node.args.vararg) and "Args:" not in (ast.get_docstring(node) or ""):
                offenders.append(_where(path, node, name))
    assert not offenders, "forward() without an Args: section:\n" + "\n".join(offenders)


def test_docstrings_use_google_style():
    """No numpy-style sections (the documentation site renders Google style)."""
    offenders = [
        _where(p, n, q) for p, n, q in _definitions()
        if ast.get_docstring(n) and NUMPY_SECTION.search(ast.get_docstring(n))
    ]
    assert not offenders, "numpy-style docstring sections:\n" + "\n".join(offenders)
