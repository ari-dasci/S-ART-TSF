"""Auto-generate the API Reference page tree from the package source.

Standard mkdocstrings recipe (mkdocs-gen-files + mkdocs-literate-nav): walk the
library source, emit one Markdown stub per module containing a single
``::: <dotted.path>`` autodoc directive, and write a ``SUMMARY.md`` so
mkdocs-literate-nav builds the navigation automatically. New modules and models
therefore appear in the docs with **no manual nav edits**.

Runs at ``mkdocs build`` time and writes only to the in-memory virtual docs tree
(via ``mkdocs_gen_files.open``), never to disk under ``docs/``.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

# The importable package is `s_transformers_lib` and its directory sits at the
# repository root (no src-layout wrapper).
ROOT_PACKAGE = "s_transformers_lib"

nav = mkdocs_gen_files.Nav()
repo_root = Path(__file__).resolve().parent.parent
pkg_dir = repo_root / ROOT_PACKAGE

for path in sorted(pkg_dir.rglob("*.py")):
    rel = path.relative_to(pkg_dir)
    # Skip private/cache modules.
    if any(part.startswith("__pycache__") for part in rel.parts):
        continue

    module_path = rel.with_suffix("")
    doc_path = rel.with_suffix(".md")
    full_doc_path = Path("reference", doc_path)

    parts = tuple(module_path.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
        doc_path = doc_path.with_name("index.md")
        full_doc_path = full_doc_path.with_name("index.md")
    elif parts and parts[-1] == "__main__":
        continue

    identifier = ".".join((ROOT_PACKAGE, *parts)) if parts else ROOT_PACKAGE
    nav_key = parts if parts else (ROOT_PACKAGE,)

    nav[nav_key] = doc_path.as_posix()
    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        fd.write(f"# `{identifier}`\n\n::: {identifier}\n")
    mkdocs_gen_files.set_edit_path(full_doc_path, path.relative_to(repo_root))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
