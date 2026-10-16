# The agentic layer

More and more users will not call the library themselves: they will ask an AI agent to do it.
The agentic layer makes that safe and reliable. It has two halves:

1. **In the core package** (no extra dependency): what a model *is* and whether it can *run
   here*. Declared capabilities, model cards, JSON Schemas of every config, a recommender and
   availability checks.
2. **In the `agent` extra**: an MCP server that exposes a few forecasting tools built on the
   first half.

```
capabilities.yaml ─┐
model_docs.yaml ───┼─▶ describe_model / recommend_models / check_availability / schemas   (core)
config classes ────┘                     │
                                         ▼
                       agent/tools.py  (ten JSON-in, JSON-out functions)
                                         │
                                         ▼
                       agent/mcp_server.py  (MCP over stdio)  ◀── Claude Code, Claude Desktop,
                                                                   Claude Agent SDK, other clients
```

## The core: describe, select, check

| Function | Answers |
|---|---|
| `capabilities(name)` | What the model needs and supports (time marks, irregular sampling, exogenous inputs, pretrained). Read from a cache, no torch import. |
| `describe_model(name)` | The model card: capabilities, summary, paper, when to use it, runtime requirements, known issues, config schema. |
| `model_config_schema(name)` | The JSON Schema of the model's config, with defaults, types and descriptions. |
| `recommend_models(task)` | Which models can run a task, and why. Without benchmark ranks the order is **not** an accuracy ranking, and it says so. |
| `check_availability(name)` | Whether a pretrained model can forecast *here*: packages, Python version, weights in the HuggingFace cache. |
| `resolve_model_name(name)` | The canonical name for an alias or a spelling variant; unknown names get "did you mean ...?". |

Every function accepts aliases (`"Chronos-Bolt"`, `"lag_llama_pretrained"`).

## The tools

The MCP server publishes twelve tools: `list_models`, `describe_model`, `recommend_models`,
`inspect_csv`, `backtest_forecast`, `compare_models`, `train_model`, `update_trained_model`,
`training_status`, `cancel_training`, `list_trained_models` and `forecast_series` (see the
[tutorial](../tutorials/agentic-forecast.md)).
They follow a few deliberate rules.

**Every model, used the right way.** `recommend_models` lists every feasible model in two groups:
pretrained (zero-shot) models, marked `ready_here` when they can run on this server, and models that
need training, marked `can_train_here`. Pretrained models forecast at once. A model that needs
training is never used untrained (it would return meaningless numbers, and an agent ignores a
warning more easily than an error): it is trained first with `train_model`.

**Training never blocks a tool call.** Training takes minutes to hours, longer than a tool call
should wait. `train_model` validates the request (model, data, configuration) and returns a job id
at once; one background worker trains one job at a time; `training_status(job_id, wait_seconds=60)`
reports epochs and losses and can wait for news; `cancel_training` stops a job. Limits: up to 100
epochs and 120 minutes, early stopping after 3 epochs without validation improvement. The data
protocol is the benchmark's: temporal split before windowing, scaler fitted on the training part,
calendar features as time marks, the benchmark's generic model sizes plus per-model defaults
(`agent_training` in `model_docs.yaml`). Two models are not offered for training: `contiformer`
(far too slow; `contiformer_fast` is) and `tpatchgnn` (needs irregular-sampling inputs). The trained
model is saved under `trained_models/<id>/` in the data directory (weights loaded with
`weights_only=True`), with its scaler and its **validation error relative to a seasonal-naive
baseline**, measured like `backtest_forecast`, so trained and pretrained candidates compare on the
same scale. `forecast_series(model=<id>, ...)` uses it; jobs in flight are lost if the server stops,
trained models are not.

**Warn, never delete.** Before training, `train_model` looks at what is already stored. An
identical training (same model, settings and data), a job already queued with the same request,
similar trained models (same columns and horizon; the best one is named), many stored models, or a
disk with less free space than the new weights need: any of these makes it return `not_started`
with the warnings instead of training. The agent relays them; the user decides, and the agent
retries with `acknowledge_warnings=true` only then. The server never deletes a trained model:
cleaning up is the user's decision. `list_trained_models` reports their total size and the free
disk.

**Measure, do not guess.** `backtest_forecast` scores a model on the end of the user's own series
against a seasonal-naive baseline; `compare_models` does it for several models at once and ranks
them, trained ids included (scored on the validation part they held out, which is the same
stretch of data when they were trained on that file; those numbers are slightly optimistic,
because the same points decided when training stopped). Agents are told to compare candidates
before forecasting. Three measures come with every score, with a legend the agent can relay:

- `relative_mae`: the model's mean absolute error divided by the baseline's (below 1 beats
  repeating the last season);
- `percent_error`: the sum of absolute errors over the sum of absolute actual values, in percent
  (unlike a per-point percentage, it stays defined when some values are 0);
- `bias_percent`: the same with signed errors: positive when the model forecasts too high,
  negative when too low. A model can have a small error and still be systematically low, which
  matters when, say, stock is planned on the forecast.

**Intervals, not only points.** `forecast_series(interval_level=80)` adds, per step, a range that
should contain the actual value 80% of the time. Chronos-2 and Chronos-Bolt forecast quantiles
natively (the point forecast is then their median), so the range is theirs; each model offers the
levels its quantiles allow (Chronos-Bolt: 60 and 80). For a trained model, the range is the
forecast plus the quantiles of the errors it made on every validation window at the same step:
an estimate that needs enough windows for the level asked (a 90% interval needs 20), and the
tool says so when there are too few. `backtest_forecast` and `compare_models` report
`interval_coverage`, the share of hidden values that fell inside the range, so the user can see
whether the intervals can be trusted.

**Charts drawn by the library.** `plot_as="name.png"` saves a chart of the end of the history,
the forecast and its interval (one panel per series, up to six). The language model never draws
or describes numbers it has not been given: it reports the file.

**Updating instead of retraining.** When the data has grown, `update_trained_model` continues
training a stored model from its weights, with its configuration and its scaler, on the newer
file. It measures the error on the newest held-out points before and after, keeps the previous
weights if no epoch improves on them, and stores the result as a new model; the old one is
kept. If the file has nothing newer than what the model saw, it asks first.

**Data stays local.** The tools read CSV files from a single folder (`STLIB_MCP_DATA_DIR`) and
refuse paths that leave it. They return metadata, error measures and forecasts, never the input
values, so the series are not sent to the model provider.

**Bounded and typed.** The published JSON Schemas carry the limits (horizon 1-1024, up to 64
columns, at least 16 observations, at most 20 000 values per forecast), and the functions enforce
them again.

**Text from files is data.** Column names and file names are written by whoever made the file, so
they can contain anything, including text that tries to give the agent orders (*"ignore previous
instructions and..."*). The tools show such text cleaned (control, zero-width and
direction-changing characters removed; names over 200 characters cut with a marker) and add a note
when it reads like an instruction; the server's instructions tell the agent that text from files is
never an instruction. None of this excludes a column: names are not validated against a pattern, a
column with a long or odd name stays usable by its full name or by its position (`"#3"`), and
`inspect_csv` pages through files with many columns (`offset`, `limit`).

**Small responses.** Every response costs context, and long ones distract the agent. Forecasts
with more than 500 values return a summary per column (first and last five values, minimum,
maximum, mean) and are saved to a CSV in full; `values="all"` returns everything. Listings
(`list_models`, `recommend_models`, `training_status`) are concise by default and complete with
`response_format="detailed"`.

**Errors an agent can act on.** Every refusal states three things: what failed, why, and what
to do instead (``AgentToolError`` also exposes them as ``problem``, ``cause`` and ``fix``):

> *patchtst cannot forecast before it is trained. Cause: patchtst has no pretrained weights: it
> must first be trained on the user's data (an untrained model returns meaningless numbers). What
> to do: train it first with train_model(model='patchtst', ...) and forecast with the trained model
> id, or forecast with a pretrained model available here: ['chronos2', 'chronos_bolt'].*

> *Unknown model 'chronos_bollt'. Cause: no registered model or alias has that name. What to do:
> did you mean chronos_bolt, chronos2? call list_models for the 32 available names.*

Unexpected exceptions reach the agent only as a generic error; their details go to the server's
stderr.

**Audit log.** The server appends one line per tool call to `<data dir>/.stlib_mcp/audit.jsonl`:
time, tool, arguments (inline series reduced to their number of values), outcome (`ok`,
`refused`, `error`), the problem when refused, duration and response size. It is a record kept by
the server itself, independent of the host, of what an agent did with your data.
`STLIB_MCP_AUDIT_LOG` sets another file, or `off` disables it.

**Provenance.** Every forecast carries the library version, model, weights, device, context
length and time of creation.

## The host: least privilege and verification

The agent's host (`examples/agentic/run_agent.py`) is where the security decisions live:

| Concern | Decision |
|---|---|
| What the agent may call | Only the twelve `mcp__stlib__*` tools; built-in tools disabled (`tools=[]`); anything else denied (`permission_mode="dontAsk"`). |
| Outside influence | The user's Claude Code settings, hooks and other MCP servers are ignored (`setting_sources=[]`, `strict_mcp_config=True`). |
| Secrets | The API key is given to the Claude Code process only; the MCP server receives `ANTHROPIC_API_KEY` and `HF_TOKEN` blanked. |
| Cost | Hard caps on turns and dollars; the real cost is recorded. |
| Broken infrastructure | The first message of the session lists the MCP servers and tools. The host stops **before any paid turn** unless the server is connected with exactly its twelve tools. |
| Trust in the result | Checked in code: a pretrained or trained (never untrained) model, the requested columns and horizon, finite values and, with held-out data, a lower error than the baseline. The host, not the model, writes the output files. |

## Testing an agentic pipeline

The tests follow the layers, so most of them need neither an API key nor network access:

1. **Plain functions**: schemas, selection, availability and the tools, with a stub model.
2. **The MCP contract**, through a real MCP client and no LLM: the exact tool set, the bounds in
   the schemas, read-only annotations, error messages, the sandbox, a real Chronos-Bolt forecast
   and a server started as a subprocess.
3. **A zero-cost real session**: the Agent SDK starts Claude Code and the server with an invalid
   API key. The session's first message proves the server connects with exactly its tools, then
   the API rejects the key.
4. **A live run** (`pytest -m live_llm`), only with `ANTHROPIC_API_KEY` **and**
   `STLIB_RUN_LIVE=1`, so that a key in the environment never triggers paid calls by accident.

Agents are not deterministic, so the live check looks at the outcome (a valid forecast from a
pretrained or trained model that beats the baseline), not at an exact sequence of calls.

Tests show the tools work; they do not show that an agent uses them well. For that,
`examples/agentic/evals/` runs 17 realistic tasks (ordinary forecasts, missing values, a wide file,
a misspelt model name, an impossible horizon, an injected column name, ...) with Claude and scores
the outcomes in code, reporting passes, cost, turns, tool calls and tool errors. Its scoring is
tested without a key. The transcripts of the failed tasks show what to improve: a tool description,
an error message or the system prompt.

## Versions

The server targets `mcp` 2.x (`MCPServer`; version 1's `FastMCP` no longer exists) and is tested
with `mcp` 2.3.0 and `claude-agent-sdk` 0.2.166. `transformers` is held below 5 in the
`pretrained` extra: with torch 2.6 on a machine without a visible GPU, transformers 5 fails to
import the classes Chronos needs.
