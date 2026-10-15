# Evaluating the forecasting agent

An agent is only as good as its tools, their descriptions and its system prompt,
and you only know how good they are by running realistic tasks and checking the
outcomes. This folder holds a small evaluation suite for the agent of
[`../run_agent.py`](../run_agent.py).

| File | What it is |
|---|---|
| `tasks.yaml` | 17 tasks: ordinary forecasts (daily, hourly, monthly), missing values, a column subset of a 40-column file, a misspelt model name, a request that would need training, training and comparing, an impossible horizon, unsorted dates, a column name with an injected instruction, a question without forecast, a missing file, a comparison of models, a forecast with an 80% range and one with a chart. Each task states what a good run looks like. |
| `make_eval_data.py` | Generates the synthetic datasets, deterministically. |
| `data/` | The CSVs the agent reads (one per dataset). |
| `holdout/` | The true future values, read only by the scorer. |
| `evaluate.py` | Runs the tasks with Claude and scores them. |

## What is checked

Outcomes, not wording or call order, because two different runs can both be
right:

- the run finished, within its cost cap, and called only the server's tools;
- when a forecast is expected: the requested columns and horizon, finite values,
  and (for most tasks) a lower mean absolute error than the seasonal-naive
  baseline on the held-out values;
- when no forecast is possible or wanted: none was produced, and the answer
  explains why (it must contain one of a few expected words);
- tools that must be called (e.g. `recommend_models` when asked which models to
  use) or must not (e.g. `train_model` when the user said not to train);
- when asked for, the prediction interval's level and the saved chart.

The scoring is a pure function (`score_task`) tested without an API key in
`tests/test_agentic_eval.py`.

## Running it

Each task runs in its own session, with a data directory that contains only that
task's CSV.

```bash
export ANTHROPIC_API_KEY=...        # or: --api-key-file ~/.anthropic_key (chmod 600)
python examples/agentic/evals/evaluate.py                          # all tasks
python examples/agentic/evals/evaluate.py --tasks daily_basic,missing_file
python examples/agentic/evals/evaluate.py --model claude-haiku-5-5 --max-total-usd 2
```

Each task has a cost cap (0.50 USD unless the task sets another), and the run
stops starting tasks once `--max-total-usd` (default 5) is spent. A full run
costs a few dollars with the default model. The output goes to
`evals/runs/<UTC time>/`:

- `results.jsonl`: one line per task with pass/fail, failed checks, cost,
  turns, tool calls, tool errors, seconds and the final answer;
- `report.md`: the same as a table, with the totals;
- `<task>/transcript.jsonl`: every tool call and result of the task, and
  `<task>/data/`, with whatever the agent saved.

The exit code is 0 only if every task passed.

## Using the results

Read the transcripts of the failed tasks. They usually point to a tool
description that is unclear, an error message that does not say what to do, or
a missing rule in `system_prompt.md`. Change one thing at a time and run the
suite again. Agents are not deterministic, so run a task several times before
concluding that it is fixed.

To add a task, append it to `tasks.yaml`. If it needs a new dataset, add a
generator to `DATASETS` in `make_eval_data.py`, then run it once to write
`data/` and `holdout/`.
