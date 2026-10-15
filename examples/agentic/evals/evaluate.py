"""Evaluate the forecasting agent on the tasks of ``tasks.yaml``.

Every task runs in its own agent session (the same least-privilege host as
``run_agent.py``) on a private copy of its dataset, and is scored **in code** by
:func:`score_task`: outcome checks only (forecast or not, error against a
baseline on held-out data, tools required or forbidden, words the answer must
contain, cost), so different but valid strategies pass.

The run records, per task: pass/fail with the failed checks, cost, turns, tool
calls, tool errors and wall time; it writes ``results.jsonl`` and a Markdown
``report.md``, and stops starting new tasks once ``--max-total-usd`` is spent.
Reading the transcripts of failed tasks is the way to improve the tool
descriptions, the errors and the system prompt.

Usage::

    export ANTHROPIC_API_KEY=...            # or --api-key-file
    python examples/agentic/evals/evaluate.py                        # every task
    python examples/agentic/evals/evaluate.py --tasks daily_basic,missing_file
    python examples/agentic/evals/evaluate.py --max-total-usd 3 --model claude-haiku-5-5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import run_agent as ra  # noqa: E402  (the example's host: options, run loop, transcript helpers)
from make_eval_data import DATASETS  # noqa: E402

KNOWN_EXPECTATIONS = {"forecast", "beats_baseline", "season", "trained_model", "interval", "files_saved",
                      "tools_required", "tools_any_of", "tools_forbidden", "answer_mentions", "max_cost_usd"}
DEFAULT_TASK_BUDGET_USD = 0.5


def load_tasks(path: Path = HERE / "tasks.yaml") -> list[dict[str, Any]]:
    """Read and validate the task file.

    Raises:
        ValueError: Duplicate ids, unknown datasets or unknown expectation keys.
    """
    tasks = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate task ids in {path}")
    for task in tasks:
        if task["dataset"] not in DATASETS:
            raise ValueError(f"{task['id']}: unknown dataset {task['dataset']!r}")
        unknown = set(task.get("expect", {})) - KNOWN_EXPECTATIONS
        if unknown:
            raise ValueError(f"{task['id']}: unknown expectations {sorted(unknown)}")
        if task["expect"].get("forecast") and not (task.get("horizon") and task.get("columns")):
            raise ValueError(f"{task['id']}: a forecast task needs horizon and columns")
    return tasks


@dataclass
class TaskResult:
    """The outcome of one task."""

    task: str
    passed: bool
    failed_checks: list[str] = field(default_factory=list)
    cost_usd: float | None = None
    turns: int | None = None
    tool_calls: int = 0
    tool_errors: int = 0
    seconds: float = 0.0
    tools_used: list[str] = field(default_factory=list)
    final_answer: str | None = None
    infrastructure_error: str | None = None


def _successful(calls: list[ra.ToolCall], tool: str) -> list[ra.ToolCall]:
    """Successful calls of ``tool`` (short name, e.g. ``forecast_series``)."""
    return [c for c in calls if c.name.endswith(f"__{tool}") and not c.is_error and c.result]


def score_task(task: dict[str, Any], records: list[dict[str, Any]], data_dir: Path | None = None,
               history: pd.DataFrame | None = None, holdout: pd.DataFrame | None = None) -> TaskResult:
    """Score one transcript against the task's expectations (pure: no SDK, no network).

    Args:
        task: The task (from ``tasks.yaml``).
        records: Transcript records of the run.
        data_dir: The agent's data directory (to read forecasts saved as CSV).
        history: The data the agent saw (for the baseline).
        holdout: The true future values, if the task has them.

    Returns:
        A :class:`TaskResult`.
    """
    expect = task.get("expect", {})
    calls = ra.extract_tool_calls(records)
    result = next((r for r in reversed(records) if r["type"] == "result"), {})
    answer = (result.get("result") or "")
    failed: list[str] = []

    if result.get("subtype") != "success" or result.get("is_error"):
        failed.append(f"agent did not finish successfully ({result.get('subtype')})")
    budget = expect.get("max_cost_usd", DEFAULT_TASK_BUDGET_USD)
    cost = result.get("total_cost_usd")
    if cost is not None and cost > budget:
        failed.append(f"cost ${cost:.3f} above ${budget}")
    foreign = sorted({c.name for c in calls if c.name not in ra.TOOLS})
    if foreign:
        failed.append(f"called tools outside the server: {foreign}")

    used = {c.name.split("__")[-1] for c in calls}
    for tool in expect.get("tools_required", []):
        if tool not in used:
            failed.append(f"did not call {tool}")
    any_of = expect.get("tools_any_of")
    if any_of and not used & set(any_of):
        failed.append(f"called none of {any_of}")
    for pattern in expect.get("files_saved", []):
        if data_dir is None or not any(Path(data_dir).glob(pattern)):
            failed.append(f"no file matching {pattern} was saved")
    for tool in expect.get("tools_forbidden", []):
        if tool in used:
            failed.append(f"called forbidden tool {tool}")
    mentions = expect.get("answer_mentions")
    if mentions and not any(str(m).lower() in answer.lower() for m in mentions):
        failed.append(f"answer mentions none of {mentions}")

    forecasts = _successful(calls, "forecast_series")
    if expect.get("forecast") is False and forecasts:
        failed.append("produced a forecast although none should be possible or wanted")
    if expect.get("forecast"):
        if not forecasts:
            failed.append("no successful forecast")
        else:
            out = forecasts[-1].result
            values = ra.forecast_values(out, data_dir)
            columns, horizon = task["columns"], task["horizon"]
            labels = {_shown_name(c): c for c in columns}
            got = {labels.get(k, k): v for k, v in values.items()}
            if sorted(got) != sorted(columns) or any(len(got[c]) != horizon for c in columns if c in got):
                failed.append(f"forecast shape: columns {sorted(got)[:5]}, lengths {[len(v) for v in got.values()][:5]}")
            elif not all(np.isfinite(got[c]).all() for c in columns):
                failed.append("forecast has non-finite values")
            elif expect.get("beats_baseline") and holdout is not None and history is not None:
                season = int(expect.get("season", 1))
                truth = holdout[columns].to_numpy(dtype=float)[:horizon]
                pred = np.array([got[c] for c in columns], dtype=float).T
                hist = history[columns].interpolate(limit_direction="both").to_numpy(dtype=float)
                base = np.vstack([hist[-season:]] * math.ceil(horizon / season))[:horizon]
                mae, mae_base = float(np.mean(np.abs(truth - pred))), float(np.mean(np.abs(truth - base)))
                if not mae < mae_base:
                    failed.append(f"MAE {mae:.3f} not below seasonal-naive {mae_base:.3f}")
            if expect.get("trained_model") and not out.get("trained_model_id"):
                failed.append("forecast did not come from a trained model")
            if expect.get("interval") and (out.get("interval") or {}).get("level") != expect["interval"]:
                failed.append(f"forecast has no {expect['interval']}% interval")

    return TaskResult(
        task=task["id"], passed=not failed, failed_checks=failed, cost_usd=cost, turns=result.get("num_turns"),
        tool_calls=len(calls), tool_errors=sum(c.is_error for c in calls),
        tools_used=[c.name.split("__")[-1] for c in calls], final_answer=answer[:2000] or None,
    )


def _shown_name(name: str) -> str:
    """How the server shows a column name (see ``s_transformers_lib.agent.tools.safe_label``)."""
    from s_transformers_lib.agent.tools import safe_label  # noqa: PLC0415

    return safe_label(name)


def run_task(task: dict[str, Any], out_dir: Path, args: argparse.Namespace, api_key: str | None) -> TaskResult:
    """Run one task in a fresh agent session and score it."""
    task_dir = out_dir / task["id"]
    data_dir = task_dir / "data"  # the agent sees only this task's file
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_name = f"{task['dataset']}.csv"
    shutil.copy(HERE / "data" / csv_name, data_dir / csv_name)
    history = pd.read_csv(data_dir / csv_name)
    holdout_path = HERE / "holdout" / csv_name
    holdout = pd.read_csv(holdout_path) if holdout_path.exists() else None
    prompt = task["prompt"].format(csv=csv_name)
    budget = task.get("expect", {}).get("max_cost_usd", DEFAULT_TASK_BUDGET_USD)
    options = ra.build_options(data_dir, model=args.model, max_turns=args.max_turns, max_budget_usd=budget,
                               offline=args.offline, api_key=api_key)
    started = time.time()
    infra = None
    try:
        records = asyncio.run(ra.run_agent(prompt, options, task_dir / "transcript.jsonl"))
    except ra.InfrastructureError as exc:
        infra = str(exc)
        records = [json.loads(line) for line in (task_dir / "transcript.jsonl").read_text().splitlines() if line]
    result = score_task(task, records, data_dir, history, holdout)
    result.seconds = round(time.time() - started, 1)
    if infra:
        result.passed, result.infrastructure_error = False, infra
        result.failed_checks.append(f"infrastructure: {infra}")
    return result


def write_report(results: list[TaskResult], out_dir: Path, model: str) -> Path:
    """Write ``report.md`` with one row per task and the totals."""
    passed = sum(r.passed for r in results)
    cost = sum(r.cost_usd or 0 for r in results)
    lines = [
        f"# Agentic evaluation — {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        f"Model `{model}` · **{passed}/{len(results)} tasks passed** · total cost ${cost:.2f} · "
        f"{sum(r.tool_calls for r in results)} tool calls ({sum(r.tool_errors for r in results)} errors)",
        "",
        "| Task | Result | Cost $ | Turns | Calls | Errors | Seconds | Failed checks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.task} | {'pass' if r.passed else 'FAIL'} | {r.cost_usd or 0:.3f} | {r.turns} | "
                     f"{r.tool_calls} | {r.tool_errors} | {r.seconds} | {'; '.join(r.failed_checks)} |")
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Run the selected tasks; return 0 if all passed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", default=None, help="Comma-separated task ids (default: all).")
    parser.add_argument("--model", default=ra.DEFAULT_MODEL)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-total-usd", type=float, default=5.0, help="Stop starting tasks beyond this spend.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    api_key = args.api_key_file.read_text(encoding="utf-8").strip() if args.api_key_file else None
    if not api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY or pass --api-key-file.", file=sys.stderr)
        return 2
    tasks = load_tasks()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    out_dir = (args.out or HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[TaskResult] = []
    spent = 0.0
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as sink:
        for task in tasks:
            if spent >= args.max_total_usd:
                print(f"budget of ${args.max_total_usd} reached; skipping the remaining tasks")
                break
            result = run_task(task, out_dir, args, api_key)
            spent += result.cost_usd or 0.0
            results.append(result)
            sink.write(json.dumps(asdict(result)) + "\n")
            sink.flush()
            print(f"[{'pass' if result.passed else 'FAIL'}] {task['id']}: ${result.cost_usd or 0:.3f}, "
                  f"{result.tool_calls} calls {'; '.join(result.failed_checks)}")
    report = write_report(results, out_dir, args.model)
    print(f"\n{sum(r.passed for r in results)}/{len(results)} passed, ${spent:.2f}; report: {report}")
    return 0 if results and all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
