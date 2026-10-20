# Forecast with an AI agent

Instead of writing code against the library, you can let an AI agent use it. The library ships an
**MCP server** (Model Context Protocol, the standard way to give an agent tools): the agent can
inspect a CSV, compare pretrained models on your own data, and forecast, while the library does
every computation.

This tutorial goes from the plain Python functions to a full Claude agent. The runnable versions
are the notebook `examples/agentic_quickstart.ipynb` and the example `examples/agentic/`.

## 1. Install

```bash
pip install "s-transformers-lib[agent-example] @ git+https://github.com/ari-dasci/S-TransformerTS.git"
```

(From a clone: `pip install -e ".[agent-example]"`; once the package is on PyPI,
`pip install "s-transformers-lib[agent-example]"`.)

| Extra | Installs | Needed for |
|---|---|---|
| `agent` | `mcp` (2.3 or newer) | the MCP server |
| `pretrained` | `chronos-forecasting`, `transformers<5`, `huggingface_hub`, `safetensors` | the pretrained models the server runs |
| `agent-example` | both of the above + `claude-agent-sdk` (which bundles the Claude Code CLI) | the example agent |

## 2. The tools, as Python functions

The server is a thin layer over `s_transformers_lib.agent.tools`, so you can try every tool
without an agent. They read CSV files only from one folder, `STLIB_MCP_DATA_DIR`:

```python
import os
from s_transformers_lib.agent import tools

os.environ["STLIB_MCP_DATA_DIR"] = "examples/agentic/data"

tools.inspect_csv("store_sales.csv")
# {'n_rows': 365, 'numeric_columns': ['store_a', 'store_b'], 'timestamp_column': 'date',
#  'frequency': 'D', 'season_length': 7, ...}

tools.recommend_models(horizon=14, n_channels=2)["pretrained"]   # pretrained models (ready_here: runs here)

cmp = tools.compare_models(["chronos2", "chronos_bolt"], "store_sales.csv", horizon=14, n_windows=2)
[(r["model"], r["mean_relative_mae"], r["mean_bias_percent"]) for r in cmp["ranking"]]
# relative_mae < 1 beats a seasonal-naive baseline; bias_percent > 0: forecasts too high

out = tools.forecast_series(cmp["best"], 14, path="store_sales.csv", save_as="forecast.csv",
                            interval_level=80, plot_as="forecast.png")
out["forecast"]["store_a"][:3], out["interval"]["lower"]["store_a"][:3], out["timestamps"][:3]
```

Models that need training are trained in the background and then used by id:

```python
job = tools.train_model("itransformer", "store_sales.csv", horizon=14, epochs=20, max_minutes=10)
status = tools.training_status(job["job_id"], wait_seconds=60)   # repeat until state == "succeeded"
tools.compare_models([job["job_id"], "chronos2"], "store_sales.csv", horizon=14)   # ranked together
tools.forecast_series(job["job_id"], 14, path="store_sales.csv", interval_level=80)
# Later, when store_sales.csv has grown: continue training instead of starting over.
tools.update_trained_model(job["job_id"], "store_sales.csv")
```

`compare_models` (and `backtest_forecast`, for one model) hides the last `horizon` points,
forecasts them and compares the error with a seasonal-naive baseline. It lets an agent
**measure** which model suits the data instead of guessing. `interval_level` adds a range that
should contain the real value that share of the time, and `plot_as` saves a chart drawn by the
library (both under `forecasts/`).

## 3. The MCP server

```bash
STLIB_MCP_DATA_DIR=/path/to/csv/folder s-transformers-mcp
# or: python -m s_transformers_lib.agent.mcp_server
```

| Tool | Does | Read-only |
|---|---|---|
| `list_models` | models, pretrained or not, ready here or not (`response_format="detailed"` adds family and summary) | yes |
| `describe_model` | the model card, requirements and availability | yes |
| `recommend_models` | every feasible model, pretrained (`ready_here`) or to train (`can_train_here`), with the reason | yes |
| `inspect_csv` | columns with their positions, rows, dates, frequency; never the values | yes |
| `backtest_forecast` | errors of a pretrained model on the end of your own series vs a baseline (relative, percent, bias) | yes |
| `compare_models` | several models (pretrained names and trained ids) ranked on the same points | yes |
| `train_model` | start training a model in the background; returns a job id, or warnings to show the user first (`acknowledge_warnings=true` to go ahead) | no |
| `update_trained_model` | continue training a stored model on grown data; error before and after; keeps the old one | no |
| `training_status` | state, epochs, losses; validation error when done (can wait up to 60 s) | yes |
| `cancel_training` | stop a queued or running job | no |
| `list_trained_models` | trained models stored on the server, their size and the free disk | yes |
| `forecast_series` | the forecast with a pretrained name or a trained id, optionally with a prediction interval, saved to `forecasts/` and drawn as a chart; a summary plus a saved CSV when it has more than 500 values | no |

It also offers three resources (`stlib://models`, `stlib://models/{name}`, `stlib://capabilities`)
and one prompt, `forecast_csv_workflow`.

Columns can be named or given by position (`"#3"`), which helps with long or unusual names. Every
call is appended to `.stlib_mcp/audit.jsonl` in the data directory (`STLIB_MCP_AUDIT_LOG` sets
another file or `off`).

### Use it from Claude Code

```bash
cd /path/to/csv/folder
claude mcp add stlib -e STLIB_MCP_DATA_DIR="$PWD" -- python -m s_transformers_lib.agent.mcp_server
```

Then ask: *"Forecast the next 30 days of sales.csv with the stlib tools and save the result."*

### Use it from Claude Desktop

Add to `claude_desktop_config.json` (absolute paths):

```json
{
  "mcpServers": {
    "stlib": {
      "command": "/path/to/python",
      "args": ["-m", "s_transformers_lib.agent.mcp_server"],
      "env": {"STLIB_MCP_DATA_DIR": "/path/to/csv/folder"}
    }
  }
}
```

## 4. A Claude agent with the Agent SDK

`examples/agentic/run_agent.py` is a complete, verified host. Its core is a least-privilege
configuration:

```python
from claude_agent_sdk import ClaudeAgentOptions, query
import sys

options = ClaudeAgentOptions(
    model="claude-sonnet-5-5",
    system_prompt=open("examples/agentic/system_prompt.md").read(),
    mcp_servers={"stlib": {
        "type": "stdio",
        "command": sys.executable,
        "args": ["-m", "s_transformers_lib.agent.mcp_server"],
        "env": {"STLIB_MCP_DATA_DIR": "/path/to/data", "ANTHROPIC_API_KEY": "", "HF_TOKEN": ""},
    }},
    strict_mcp_config=True,          # only this server
    tools=[],                        # no built-in tools: no shell, files or web
    allowed_tools=[f"mcp__stlib__{t}" for t in (
        "list_models", "describe_model", "recommend_models",
        "inspect_csv", "compare_models", "forecast_series")],
    permission_mode="dontAsk",       # anything else is denied
    setting_sources=[],              # ignore user settings and hooks
    max_turns=16, max_budget_usd=0.50,
    env={"MCP_TIMEOUT": "120000"},   # importing torch can take > 30 s
)

async for message in query(prompt="Forecast 14 days of store_sales.csv.", options=options):
    ...
```

Run the whole example (it needs `ANTHROPIC_API_KEY`):

```bash
python examples/agentic/run_agent.py
```

It stops before any paid turn if the server is not connected with exactly its twelve tools. After
the run it checks the outcome **in code**: a pretrained model, the right columns and horizon,
finite values and, on the demo data, a lower error than the seasonal-naive baseline on 14
held-out days that the agent cannot read. It writes `summary.json`, `transcript.jsonl` and
`forecast.csv`.

## Next

- [The agentic layer](../explanation/agentic-layer.md): the design, the security model and the
  good practices behind it.
- [Choose a model](../how-to/choose-a-model.md): the same selection logic from Python.
