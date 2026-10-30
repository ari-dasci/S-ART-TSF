"""Build examples/agentic_quickstart.ipynb from the cell sources below.

The notebook is generated, not hand-edited, so its source stays reviewable in
this file. After building, execute it (it needs the ``agent`` and
``pretrained`` extras, and Chronos-Bolt's weights) to store the outputs::

    python scripts/build_agentic_notebook.py
    jupyter nbconvert --to notebook --execute --inplace examples/agentic_quickstart.ipynb

or with ``--execute`` here, which runs it with nbclient from ``examples/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "agentic_quickstart.ipynb"

CELLS: list[tuple[str, str]] = [
    ("md", """# Agentic quickstart: forecasting through tools an AI agent can call

`s-transformers-lib` can be used by an AI agent instead of a person. This notebook walks
through the three layers, from the bottom up:

1. **The Python API the tools are built on**: discover models, check what can run here,
   recommend, backtest pretrained models, train another one, and forecast a CSV with the same
   functions the MCP server exposes.
2. **The MCP server**, seen through a real MCP client: exactly what an agent is offered.
3. **A Claude agent** that uses the server on its own (needs an Anthropic API key).

Requirements: `pip install "s-transformers-lib[agent-example]"`. Parts 1 and 2 run on CPU
and need no API key; they download Chronos-Bolt's weights (about 190 MB) once.
The complete agent example, with verification and outputs, is in `examples/agentic/`."""),
    ("code", """import os
from pathlib import Path

import pandas as pd

import s_transformers_lib as st
from s_transformers_lib.agent import tools

DATA_DIR = Path("agentic/data").resolve()      # demo CSV: 365 days of sales of two stores
print("s-transformers-lib", st.__version__, "-", len(st.list_models()), "models")"""),
    ("md", """## 1. The Python API

### Which models can forecast here, without training?

Five of the 31 models are pretrained foundation models. `check_availability` says whether
each one can run in *this* environment (packages, Python version, weights) without
importing it."""),
    ("code", """rows = []
for name in st.filter_models(lambda c: c.is_pretrained_zeroshot):
    a = st.check_availability(name)
    rows.append({"model": name, "ready": a.can_forecast_zero_shot, "weights": a.weights,
                 "why not": "; ".join(a.reasons)})
pd.DataFrame(rows)"""),
    ("md", """### Recommend models for a task

`recommend_models` filters by the declared capabilities and orders the candidates by the
benchmark ranking shipped with the library (here the short-horizon one, since the horizon is 14
steps). That benchmark used public datasets, so the way to choose for this data is to measure
(below)."""),
    ("code", """task = st.TaskDescriptor(horizon=14, n_channels=2, zero_shot_only=True)
pd.DataFrame(st.recommend_models(task, check_availability=True))[["name", "family", "why", "notes"]]"""),
    ("code", """card = st.describe_model("Chronos-Bolt", with_config_schema=False)   # aliases work
print(card.name, "|", card.paper)
print(card.summary)
print("good for:", card.selection_hints["good_for"])
print("requirements:", card.requirements)"""),
    ("md", """### The agent tools, called from Python

The MCP server is a thin layer over `s_transformers_lib.agent.tools`. The tools only read
CSV files under `STLIB_MCP_DATA_DIR` and never return the input values: an agent sees
metadata, error measures and forecasts."""),
    ("code", """os.environ["STLIB_MCP_DATA_DIR"] = str(DATA_DIR)
info = tools.inspect_csv("store_sales.csv")
{k: info[k] for k in ("n_rows", "numeric_columns", "timestamp_column", "start", "end", "frequency", "season_length")}"""),
    ("md", """### Measure before choosing

`compare_models` ranks several models in one call. Each pretrained model forecasts the last
14 days (here twice: two consecutive windows) and is compared with a seasonal-naive baseline
(the same weekday one week earlier): `relative_mae` below 1 beats it, `percent_error` is the
average error as a percentage of the sales, and `bias_percent` says whether the model
forecasts too high (+) or too low (-)."""),
    ("code", """ready = [r["model"] for r in rows if r["ready"]]
cmp = tools.compare_models(ready, "store_sales.csv", horizon=14, n_windows=2)
print(cmp["baseline"])
pd.DataFrame(cmp["ranking"]).set_index("rank")[["model", "mean_relative_mae", "mean_percent_error", "mean_bias_percent"]]"""),
    ("md", """### Train a model that needs training

`recommend_models` also lists the 26 models that are trained on the user's data. `train_model`
starts the training in the background and returns at once; `training_status` follows it. The
trained model is scored on its held-out data (the last 2 x 14 days, as in the comparison
above), so `compare_models` can rank it with the pretrained models."""),
    ("code", """rec = tools.recommend_models(horizon=14, n_channels=2, top_k=5)
print("pretrained:     ", [(c["name"], c["ready_here"]) for c in rec["pretrained"]])
print("needs training: ", [(c["name"], c["can_train_here"]) for c in rec["needs_training"]])

job = tools.train_model("itransformer", "store_sales.csv", horizon=14, epochs=20, max_minutes=5, seed=0)
status = job
while status["state"] in ("queued", "running"):
    status = tools.training_status(job["job_id"], wait_seconds=30)
    print(f"{status['state']:9s} epoch {status['epoch']:2d}  {status['message']}")
print("stopped:", status["result"]["stopped"])
cmp = tools.compare_models([job["job_id"], *ready], "store_sales.csv", horizon=14)
best = cmp["best"]
print("best overall:", best)
pd.DataFrame(cmp["ranking"]).set_index("rank")[["model", "kind", "mean_relative_mae", "mean_percent_error", "mean_bias_percent"]]"""),
    ("md", """### Forecast with an interval and a chart

`interval_level=80` adds a range per day that should contain the real value 80% of the time
(pretrained models take it from their own quantile forecasts; trained models estimate it from
their validation errors). `plot_as` saves a chart drawn by the library."""),
    ("code", """out = tools.forecast_series(best, horizon=14, path="store_sales.csv", save_as="store_sales_forecast.csv",
                            interval_level=80, plot_as="store_sales_forecast.png")
print("saved to", out["saved_to"], "and", out["plot_saved_to"], "| model:", out["model"],
      "| trained id:", out["trained_model_id"])
print("interval:", out["interval"]["method"])
table = pd.DataFrame({"forecast": out["forecast"]["store_a"], "lower 80%": out["interval"]["lower"]["store_a"],
                      "upper 80%": out["interval"]["upper"]["store_a"]}, index=pd.to_datetime(out["timestamps"]))
table.round(1).head(7)"""),
    ("code", """from IPython.display import Image
Image(filename=str(DATA_DIR / out["plot_saved_to"]))"""),
    ("md", """When new observations arrive, `update_trained_model` continues training a stored model on
the grown file (same columns, horizon and settings) and reports its error before and after.
Here the file has not grown, so the tool asks first instead of training:"""),
    ("code", """tools.update_trained_model(job["job_id"], "store_sales.csv")["warnings"]"""),
    ("md", """Errors are meant to be read by an agent: each one says what failed, why, and what to do instead."""),
    ("code", """for call in (lambda: tools.forecast_series("patchtst", 14, path="store_sales.csv"),
             lambda: tools.describe_model("chronos_bollt"),
             lambda: tools.inspect_csv("../../etc/passwd")):
    try:
        call()
    except tools.AgentToolError as exc:
        print(f"- problem: {exc.problem}\\n  cause:   {exc.cause}\\n  fix:     {exc.fix}\\n")"""),
    ("md", """## 2. The MCP server, as an agent sees it

An MCP client connects to the server (here in-process; Claude Code and the Agent SDK
launch `python -m s_transformers_lib.agent.mcp_server` as a subprocess) and lists the
tools with their descriptions and JSON Schemas."""),
    ("code", """from mcp import Client
from s_transformers_lib.agent.mcp_server import mcp as server

async with Client(server) as client:
    listed = (await client.list_tools()).tools
    for t in listed:
        ro = "read-only" if t.annotations.read_only_hint else "writes"
        print(f"{t.name:21s} [{ro:9s}] {t.description[:90]}")
    result = await client.call_tool("forecast_series", {"model": "patchtst", "horizon": 7, "path": "store_sales.csv"})
    print("\\nis_error:", result.is_error, "->", result.content[0].text[:160])"""),
    ("code", """schema = next(t for t in listed if t.name == "forecast_series").input_schema
{k: schema["properties"][k] for k in ("horizon", "fill_missing")}"""),
    ("md", """## 3. A Claude agent using the server

`examples/agentic/run_agent.py` starts Claude through the Claude Agent SDK with **only**
this server's twelve tools (no shell, files or web), a $0.50 budget and a short system prompt.
Claude inspects the CSV, compares candidates, forecasts with the best one, and the host
verifies the result in code against 14 held-out days the agent never sees.

This cell needs `ANTHROPIC_API_KEY`; without it, it only prints the command."""),
    ("code", """import sys

sys.path.insert(0, str(Path("agentic").resolve()))
import run_agent

if os.environ.get("ANTHROPIC_API_KEY"):
    exit_code = run_agent.main(["--out", "agentic/runs/notebook"])
    print("exit code:", exit_code)
else:
    print("ANTHROPIC_API_KEY is not set: skipping the live agent run.")
    print("Run it with:  ANTHROPIC_API_KEY=... python examples/agentic/run_agent.py")
    print("Tools the agent is allowed to use:", run_agent.TOOLS)"""),
    ("md", """## Next steps

- `examples/agentic/README.md`: the full example (outputs, verification, security model,
  troubleshooting) and how to register the server in **Claude Code**
  (`claude mcp add stlib -e STLIB_MCP_DATA_DIR="$PWD" -- python -m s_transformers_lib.agent.mcp_server`)
  or **Claude Desktop**.
- To train one of the 26 from-scratch models, use the Python API (`create_model(...).fit(...)`);
  see the model quickstart notebooks."""),
]


def build() -> nbformat.NotebookNode:
    """Return the notebook built from :data:`CELLS`."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, source in CELLS:
        cell = nbformat.v4.new_markdown_cell(source) if kind == "md" else nbformat.v4.new_code_cell(source)
        nb.cells.append(cell)
    return nb


def main() -> None:
    """Write the notebook; with ``--execute``, run it from ``examples/`` and store the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    nb = build()
    if args.execute:
        from nbclient import NotebookClient  # noqa: PLC0415

        NotebookClient(nb, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    nbformat.write(nb, NOTEBOOK)
    print(f"wrote {NOTEBOOK.relative_to(ROOT)} ({len(nb.cells)} cells, executed={args.execute})")


if __name__ == "__main__":
    main()
