"""Auto-generate one documentation page per registered model.

Each page is composed from three sources, every one authored in exactly one
place (no duplicated prose):

1. **Model card** — rendered from :func:`s_transformers_lib.describe_model`, the
   *same* card the agentic layer serves over MCP. Capabilities come from each
   model's declared ``ModelCapabilities``; the prose comes from
   ``s_transformers_lib/model_docs.yaml``; empirical ``runtime`` evidence is
   filled by the benchmark when available.
2. **API reference** — a mkdocstrings ``:::`` directive for the model package.
3. **Quickstart notebook** — copied into the docs tree and rendered by
   mkdocs-jupyter, when the model ships one under ``examples/``.

Also writes ``models/SUMMARY.md`` for mkdocs-literate-nav, so a newly registered
model appears in the navigation automatically.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

from s_transformers_lib import describe_model, list_models

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples"
# Optional hand-written card overrides (take precedence over the generated one).
CARDS_DIR = REPO_ROOT / "docs" / "cards"

_CAP_LABELS = {
    "supports_regular_mts": "Regular multivariate series",
    "supports_univariate": "Univariate series",
    "requires_time_marks": "Requires time marks (`x_mark`/`y_mark`)",
    "requires_exogenous": "Requires exogenous covariates",
    "requires_irregular_times": "Requires irregular sampling inputs",
    "requires_spatial_structure": "Requires spatial structure",
    "is_pretrained_zeroshot": "Pretrained / zero-shot",
}


def _notebook_for(name: str) -> Path | None:
    """Return the model's example notebook, honouring both naming patterns."""
    for candidate in (f"quickstart_{name}.ipynb", f"{name}_demo.ipynb"):
        path = EXAMPLES / candidate
        if path.is_file():
            return path
    return None


def _render_card(name: str) -> str:
    """Render the generated model card as Markdown."""
    card = describe_model(name, with_config_schema=False)
    lines = [f"# {name}", ""]
    if card.known_issue:
        lines += ['!!! warning "Known issue"', f"    {card.known_issue}", ""]
    if card.summary:
        lines += [card.summary, ""]
    if card.paper:
        lines += [f"**Paper:** {card.paper}", ""]
    lines += [f"**Family:** `{card.family}`", "", "## Capabilities", ""]
    lines += ["| Capability | |", "|---|---|"]
    caps = card.capabilities
    for field, label in _CAP_LABELS.items():
        mark = "✅" if getattr(caps, field, False) else "—"
        lines.append(f"| {label} | {mark} |")
    lines.append("")

    hints = card.selection_hints or {}
    if hints:
        lines += ["## When to use it", ""]
        for key in ("good_for", "avoid_when"):
            values = hints.get(key)
            if values:
                title = "Good for" if key == "good_for" else "Avoid when"
                lines.append(f"- **{title}:** {', '.join(values)}")
        lines.append("")

    if card.requirements:
        req = card.requirements
        lines += ["## Requirements (pretrained weights)", ""]
        if req.get("install"):
            lines.append(f"- **Install:** `{req['install']}`")
        if req.get("python_min"):
            lines.append(f"- **Python:** {req['python_min']} or newer")
        if req.get("weights"):
            lines.append(f"- **Weights:** {', '.join(f'`{w}`' for w in req['weights'])} (downloaded on first use)")
        for key, label in (("max_context_length", "Max context"), ("native_prediction_length", "Native horizon")):
            if req.get(key):
                lines.append(f"- **{label}:** {req[key]} steps")
        lines.append("")

    if card.runtime:
        lines += ["## Runtime notes (measured by the benchmark)", ""]
        for key, value in card.runtime.items():
            lines.append(f"- **{key}:** {value}")
        lines.append("")
    return "\n".join(lines)


nav = mkdocs_gen_files.Nav()

for name in sorted(list_models()):
    page = Path("models", f"{name}.md")
    nav[(name,)] = f"{name}.md"

    override = CARDS_DIR / f"{name}.md"
    card_md = override.read_text() if override.is_file() else _render_card(name)

    notebook = _notebook_for(name)
    notebook_rel = None
    if notebook is not None:
        # Copy into the virtual docs tree so mkdocs-jupyter renders it.
        notebook_rel = Path("models", "notebooks", notebook.name)
        with mkdocs_gen_files.open(notebook_rel, "wb") as fd:
            fd.write(notebook.read_bytes())

    with mkdocs_gen_files.open(page, "w") as fd:
        fd.write(card_md.rstrip() + "\n\n")
        fd.write("## API\n\n")
        fd.write(f"::: s_transformers_lib.models.{name}\n\n")
        if notebook_rel is not None:
            fd.write("## Quickstart notebook\n\n")
            fd.write(f"[Open the {name} quickstart](notebooks/{notebook.name})\n")
    mkdocs_gen_files.set_edit_path(page, Path("scripts/gen_model_pages.py"))

with mkdocs_gen_files.open("models/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
