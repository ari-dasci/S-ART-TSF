"""The documentation must agree with the code.

Catches the drift that accumulates silently: imports of the removed ``src``
package, model counts that no longer match the registry, models without a
card, MCP tools missing from the docs, and site pages missing from the nav.
"""

import json
import re
from pathlib import Path

import pytest
import yaml

from s_transformers_lib import list_models
from s_transformers_lib.agent.tools import TOOL_NAMES
from s_transformers_lib.model_cards import load_model_docs

ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").rglob("*.md"))]
NOTEBOOKS = sorted((ROOT / "examples").glob("*.ipynb"))


def _notebook_code(path: Path) -> str:
    """All code-cell sources of a notebook."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


@pytest.mark.parametrize("path", DOC_FILES + NOTEBOOKS, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_imports_of_the_removed_src_package(path):
    """The package is s_transformers_lib; ``src`` no longer exists."""
    text = _notebook_code(path) if path.suffix == ".ipynb" else path.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from src[. ]|import src\b)", text, flags=re.M)


def test_every_model_has_a_complete_card():
    """model_docs.yaml documents exactly the registered models, each with summary and paper."""
    docs = load_model_docs()
    assert set(docs) == set(list_models())
    incomplete = [name for name, entry in docs.items() if not entry.get("summary") or not entry.get("paper")]
    assert not incomplete


def test_pretrained_models_document_their_requirements():
    """Every pretrained wrapper lists its packages and weights (read by check_availability)."""
    from s_transformers_lib import capabilities

    docs = load_model_docs()
    for name in list_models():
        if capabilities(name).is_pretrained_zeroshot:
            requirements = docs[name].get("requirements", {})
            assert requirements.get("python_packages") and requirements.get("weights"), name


def test_every_model_has_a_quickstart_notebook():
    """examples/ has a notebook for every registered model (the docs embed it on the model page)."""
    names = {p.stem for p in NOTEBOOKS}
    missing = [m for m in list_models() if f"quickstart_{m}" not in names and f"{m}_demo" not in names]
    assert missing == []


def test_model_counts_match_the_registry():
    """README, AGENTS.md and the package description cite the real number of models."""
    n = len(list_models())
    assert f"**Total models: {n}**" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"**{n} Transformer models" in (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(rf'description = ".*\b{n} transformer models', pyproject)


@pytest.mark.parametrize("doc", ["README.md", "AGENTS.md", "docs/explanation/agentic-layer.md",
                                 "docs/tutorials/agentic-forecast.md", "examples/agentic/README.md"])
def test_every_mcp_tool_is_documented(doc):
    """The agent-facing docs name every tool the MCP server exposes."""
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert [t for t in TOOL_NAMES if f"`{t}" not in text] == []


def test_site_nav_points_to_existing_pages():
    """Every page listed in mkdocs.yml's nav exists under docs/."""

    class _Loader(yaml.SafeLoader):
        """SafeLoader that ignores MkDocs' !!python tags."""

    _Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)
    config = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_Loader)

    def pages(node):
        if isinstance(node, str):
            yield node
        elif isinstance(node, list):
            for item in node:
                yield from pages(item)
        elif isinstance(node, dict):
            for value in node.values():
                yield from pages(value)

    # Pages written at build time by the gen-files scripts, not stored under docs/.
    generated = {"benchmark/ranking.md"}
    missing = [p for p in pages(config["nav"])
               if p.endswith(".md") and p not in generated and not (ROOT / "docs" / p).is_file()]
    assert not missing
