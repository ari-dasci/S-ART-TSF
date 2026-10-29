"""Auto-generate one documentation page per registered model.

Each page is composed from three sources, every one authored in exactly one
place (no duplicated prose):

1. **Model card** — rendered from :func:`s_transformers_lib.describe_model`, the
   *same* card the agentic layer serves over MCP. Capabilities come from each
   model's declared ``ModelCapabilities``; the prose comes from
   ``s_transformers_lib/model_docs.yaml``; the measured ``runtime`` section
   comes from the benchmark evidence shipped with the library.
2. **API reference** — a mkdocstrings ``:::`` directive for the model package.
3. **Quickstart notebook** — copied into the docs tree and rendered by
   mkdocs-jupyter, when the model ships one under ``examples/``.

Also writes ``models/SUMMARY.md`` for mkdocs-literate-nav, so a newly registered
model appears in the navigation automatically, and ``benchmark/ranking.md``, the
full benchmark ranking, from ``s_transformers_lib/runtime_evidence.json``.
"""

from __future__ import annotations

from pathlib import Path

import mkdocs_gen_files

from s_transformers_lib import describe_model, list_models, load_benchmark_evidence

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
        lines += ["## Benchmark results (measured)", ""]
        lines += [f"- {line}" for line in _benchmark_lines(card.runtime)]
        lines += ["", "Protocol and full ranking: [Benchmark & Results](../benchmark/results.md).", ""]
    return "\n".join(lines)


# Display names of the benchmark scenarios and of their metrics.
SCENARIO_LABELS = {"long_horizon": ("Long-horizon", "MAE"), "short_horizon": ("Short-horizon (M4)", "OWA")}


def _benchmark_lines(runtime: dict) -> list[str]:
    """Render a model's benchmark record as short Markdown sentences."""
    lines = []
    for scenario, (label, metric) in SCENARIO_LABELS.items():
        result = runtime.get(scenario)
        if not result:
            continue
        text = (f"**{label}:** position {result['position']} of {result['of']} "
                f"(mean {metric} rank {result['mean_rank']:.2f}")
        text += f", overall OWA {result['owa']:.3f})" if "owa" in result else ")"
        if result.get("tied_with_best"):
            text += ", statistically tied with the best (Nemenyi, 5 %)"
        lines.append(text + ".")
    cost = runtime.get("cost") or {}
    if cost.get("params") is not None:
        lines.append(f"**Cost:** {cost['params'] / 1e6:.2f} M parameters, "
                     f"{cost.get('peak_gpu_mb')} MB peak GPU memory in the benchmark runs.")
    if runtime.get("benchmark_settings"):
        lines.append(f"**Benchmark settings:** {runtime['benchmark_settings']}.")
    return lines


def _ranking_page(evidence: dict) -> str:
    """Render the full benchmark ranking (both scenarios) as a Markdown page."""
    source = evidence.get("source", {})
    lines = ["# Benchmark ranking", "",
             "Generated from `s_transformers_lib/runtime_evidence.json`, the file that "
             "`recommend_models` and the model cards read. " + source.get("protocol", ""), "",
             f"Report generated at {source.get('report_generated_at', 'n/a')}. {source.get('cost', '')}", ""]
    models = evidence.get("models", {})
    for scenario, (label, metric) in SCENARIO_LABELS.items():
        info = evidence.get("scenarios", {}).get(scenario)
        if not info:
            continue
        lines += [f"## {label}", "", info["description"], "",
                  f"{info['n_models']} models over {info['n_tasks']} tasks. Critical difference "
                  f"{info['critical_difference']:.2f}: the models marked = cannot be told apart from "
                  "the best at the 5 % level (Nemenyi).", ""]
        has_owa = any("owa" in m.get(scenario, {}) for m in models.values())
        header = f"| Position | Model | Mean {metric} rank |" + (" OWA |" if has_owa else "") + " Tied with the best | Parameters (M) | Peak GPU (MB) |"
        lines += [header, "|" + "---|" * (header.count("|") - 1)]
        rows = sorted((m for m in models.items() if scenario in m[1]), key=lambda kv: (kv[1][scenario]["mean_rank"], kv[0]))
        for name, entry in rows:
            r, cost = entry[scenario], entry.get("cost") or {}
            params = f"{cost['params'] / 1e6:.2f}" if cost.get("params") is not None else ""
            owa = f" {r['owa']:.3f} |" if has_owa else ""
            lines.append(f"| {r['position']} | [{name}](../models/{name}.md) | {r['mean_rank']:.2f} |{owa} "
                         f"{'=' if r['tied_with_best'] else ''} | {params} | {cost.get('peak_gpu_mb', '')} |")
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

_evidence = load_benchmark_evidence()
if _evidence:
    with mkdocs_gen_files.open("benchmark/ranking.md", "w") as fd:
        fd.write(_ranking_page(_evidence))
    mkdocs_gen_files.set_edit_path("benchmark/ranking.md", Path("scripts/gen_model_pages.py"))
