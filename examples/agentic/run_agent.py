"""Ask a Claude agent to forecast a CSV through s-transformers-lib's MCP server, then verify it.

The script is the *host* of an agentic pipeline:

1. It starts Claude (through the Claude Agent SDK) with exactly one MCP server,
   ``stlib`` (``python -m s_transformers_lib.agent.mcp_server``), and no other
   tool: no shell, no file access, no web.
2. It gives Claude a task ("forecast the next 14 days of store_sales.csv") and
   the instructions in ``system_prompt.md``. Claude decides which tools to call;
   the library does every computation.
3. It records every tool call and result (``transcript.jsonl``), checks the
   outcome in code (``verify_run``), writes the forecast it found in the
   transcript (``forecast.csv``) and a summary with cost and versions
   (``summary.json``).

Before any paid turn it checks that the MCP server is connected and exposes
exactly the expected tools; if not, it stops.

Usage::

    export ANTHROPIC_API_KEY=...            # or: --api-key-file ~/.config/stlib/anthropic_key
    python examples/agentic/run_agent.py    # demo data, verified against a holdout
    python examples/agentic/run_agent.py --csv my_data.csv --horizon 30 --columns sales

Requires ``pip install "s-transformers-lib[agent-example]"`` (MCP server,
pretrained models and the Claude Agent SDK, which bundles the Claude Code CLI).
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

from s_transformers_lib.agent.tools import TOOL_NAMES

HERE = Path(__file__).resolve().parent
SERVER_NAME = "stlib"
#: The server's tools, as Claude Code names them (mcp__<server>__<tool>).
TOOLS = [f"mcp__{SERVER_NAME}__{name}" for name in TOOL_NAMES]
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_TASK = (
    "Forecast the daily sales of both stores in {csv} for the next {horizon} days. "
    "Save the forecast as {save_as}."
)


# ---------------------------------------------------------------------------
# Agent configuration
# ---------------------------------------------------------------------------


def server_env(data_dir: Path, offline: bool) -> dict[str, str]:
    """Environment of the MCP server process.

    Claude Code passes its own environment to the servers it launches, so the
    secrets the server does not need are blanked explicitly.

    Args:
        data_dir: The only directory the server may read (and write forecasts to).
        offline: Forbid weight downloads (``HF_HUB_OFFLINE=1``).

    Returns:
        Variables merged over the inherited environment.
    """
    env = {
        "STLIB_MCP_DATA_DIR": str(data_dir),
        "ANTHROPIC_API_KEY": "",  # the server never talks to the API
        "HF_TOKEN": "",           # the pretrained weights used here are public
    }
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    return env


def build_options(
    data_dir: Path,
    *,
    model: str = DEFAULT_MODEL,
    max_turns: int = 16,
    max_budget_usd: float = 0.50,
    offline: bool = False,
    api_key: str | None = None,
    stderr_lines: list[str] | None = None,
):
    """Return the ``ClaudeAgentOptions`` of a least-privilege forecasting agent.

    Args:
        data_dir: Directory the MCP server may read.
        model: Claude model id.
        max_turns: Hard cap on agent turns.
        max_budget_usd: Hard cap on spend for the run.
        offline: Forbid weight downloads in the server.
        api_key: API key for the Claude Code process only (else inherited).
        stderr_lines: List that collects the CLI's stderr (for the summary).

    Returns:
        The options object.
    """
    from claude_agent_sdk import ClaudeAgentOptions  # noqa: PLC0415

    cli_env = {"MCP_TIMEOUT": "120000"}  # importing torch from network storage can take > 30 s
    if api_key:
        cli_env["ANTHROPIC_API_KEY"] = api_key
    return ClaudeAgentOptions(
        model=model,
        system_prompt=(HERE / "system_prompt.md").read_text(encoding="utf-8"),
        mcp_servers={
            SERVER_NAME: {
                "type": "stdio",
                "command": sys.executable,
                "args": ["-m", "s_transformers_lib.agent.mcp_server"],
                "env": server_env(data_dir, offline),
            }
        },
        strict_mcp_config=True,      # only this server, never the user's other MCP servers
        tools=[],                    # no built-in tools (Bash, Read, Write, WebFetch, ...)
        allowed_tools=TOOLS,         # the server's tools run without permission prompts
        permission_mode="dontAsk",   # anything not allowed is denied, never asked
        setting_sources=[],          # ignore the user's settings, hooks and CLAUDE.md
        max_turns=max_turns,
        max_budget_usd=max_budget_usd,
        cwd=str(data_dir),
        env=cli_env,
        stderr=(stderr_lines.append if stderr_lines is not None else None),
    )


# ---------------------------------------------------------------------------
# Running and recording
# ---------------------------------------------------------------------------


class InfrastructureError(RuntimeError):
    """The MCP server is not usable; raised before any paid model turn."""


def _block_text(content: Any) -> str:
    """Flatten a tool-result content (string or list of blocks) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))


def check_init(data: dict[str, Any]) -> list[str]:
    """Return the problems found in the session's ``init`` message (empty = fine).

    Args:
        data: ``SystemMessage.data`` of the ``init`` message.

    Returns:
        Human-readable problems: server not connected, tools missing, or
        built-in tools present.
    """
    problems = []
    servers = {s.get("name"): s.get("status") for s in data.get("mcp_servers", [])}
    if servers.get(SERVER_NAME) != "connected":
        problems.append(f"MCP server '{SERVER_NAME}' status is {servers.get(SERVER_NAME)!r}, not 'connected'")
    tools = set(data.get("tools", []))
    missing = sorted(set(TOOLS) - tools)
    if missing:
        problems.append(f"tools missing from the session: {missing}")
    extra = sorted(t for t in tools if not t.startswith(f"mcp__{SERVER_NAME}__"))
    if extra:
        problems.append(f"unexpected tools available to the agent: {extra}")
    return problems


async def run_agent(prompt: str, options, transcript_path: Path) -> list[dict[str, Any]]:
    """Run the agent and write one JSON record per event to ``transcript_path``.

    Args:
        prompt: The task given to Claude.
        options: ``ClaudeAgentOptions`` (see :func:`build_options`).
        transcript_path: JSONL file to write.

    Returns:
        The records: ``init``, ``text``, ``tool_use``, ``tool_result`` and ``result``.

    Raises:
        InfrastructureError: If the server is not connected or the tool set is
            wrong; the session is closed before the model is called.
    """
    from claude_agent_sdk import query  # noqa: PLC0415

    records: list[dict[str, Any]] = []
    with transcript_path.open("w", encoding="utf-8") as out:

        def emit(record: dict[str, Any]) -> None:
            records.append(record)
            out.write(json.dumps(record, default=str) + "\n")
            out.flush()

        try:
            async for message in query(prompt=prompt, options=options):
                _record(message, emit)
        except InfrastructureError:
            raise
        except Exception as exc:  # e.g. the SDK raises after an API error result; keep the transcript
            emit({"type": "sdk_error", "error": f"{type(exc).__name__}: {exc}"})
    return records


def _record(message: Any, emit) -> None:
    """Turn one SDK message into transcript records (see :func:`run_agent`).

    Raises:
        InfrastructureError: On an ``init`` message that shows a broken server.
    """
    from claude_agent_sdk import (  # noqa: PLC0415
        AssistantMessage,
        ResultMessage,
        SystemMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    if isinstance(message, SystemMessage) and message.subtype == "init":
        emit({"type": "init", "model": message.data.get("model"), "tools": message.data.get("tools"),
              "mcp_servers": message.data.get("mcp_servers"),
              "claude_code_version": message.data.get("claude_code_version")})
        problems = check_init(message.data)
        if problems:
            raise InfrastructureError("; ".join(problems))
    elif isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock) and block.text.strip():
                emit({"type": "text", "text": block.text})
            elif isinstance(block, ToolUseBlock):
                emit({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
    elif isinstance(message, UserMessage) and isinstance(message.content, list):
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                emit({"type": "tool_result", "id": block.tool_use_id, "is_error": bool(block.is_error),
                      "text": _block_text(block.content)})
    elif isinstance(message, ResultMessage):
        emit({"type": "result", "subtype": message.subtype, "is_error": message.is_error,
              "num_turns": message.num_turns, "total_cost_usd": message.total_cost_usd,
              "duration_ms": message.duration_ms, "result": message.result,
              "usage": message.usage, "errors": message.errors})


# ---------------------------------------------------------------------------
# Verification (pure functions: no SDK, no network)
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """One tool call of the agent and its result."""

    name: str
    input: dict[str, Any]
    is_error: bool = False
    text: str = ""
    result: dict[str, Any] | None = None


def extract_tool_calls(records: list[dict[str, Any]]) -> list[ToolCall]:
    """Pair every ``tool_use`` record with its ``tool_result``, in call order.

    Args:
        records: Transcript records (see :func:`run_agent`).

    Returns:
        The calls; ``result`` holds the parsed JSON when the result is JSON.
    """
    results = {r["id"]: r for r in records if r["type"] == "tool_result"}
    calls = []
    for record in records:
        if record["type"] != "tool_use":
            continue
        res = results.get(record["id"], {})
        call = ToolCall(name=record["name"], input=record.get("input", {}),
                        is_error=bool(res.get("is_error", True)), text=res.get("text", ""))
        try:
            parsed = json.loads(call.text) if call.text else None
            call.result = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            call.result = None
        calls.append(call)
    return calls


@dataclass
class Check:
    """One verification check."""

    name: str
    passed: bool
    detail: str
    required: bool = True


@dataclass
class Verification:
    """The outcome of :func:`verify_run`."""

    passed: bool
    checks: list[Check] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {"passed": self.passed, "checks": [asdict(c) for c in self.checks]}


def forecast_values(out: dict[str, Any], data_dir: Path | None) -> dict[str, list[float]]:
    """The forecast values of a forecast_series result, per column.

    Small forecasts come back inline (``forecast``); large ones as a summary,
    with the full values in the CSV the server saved under ``data_dir``.
    """
    if out.get("forecast") is not None:
        return out["forecast"]
    if data_dir is None or not out.get("saved_to"):
        return {}
    frame = pd.read_csv(Path(data_dir) / out["saved_to"])
    return {c: frame[c].tolist() for c in frame.columns[1:]}


def _seasonal_naive(history: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Repeat the last ``season`` rows of ``history`` ``(T, C)`` to ``horizon`` rows."""
    last = history[-season:]
    return np.vstack([last] * math.ceil(horizon / season))[:horizon]


def verify_run(
    records: list[dict[str, Any]],
    *,
    horizon: int,
    columns: list[str],
    max_budget_usd: float,
    history: pd.DataFrame | None = None,
    holdout: pd.DataFrame | None = None,
    season: int = 7,
    data_dir: Path | None = None,
) -> Verification:
    """Check, in code, that the agent produced a correct forecast.

    Required checks: the server was connected and only its tools were used; the
    agent finished successfully within budget; at least one ``forecast_series``
    succeeded with a pretrained or a trained model; the last one has the requested columns,
    ``horizon`` finite values per column, and (with a holdout) a lower MAE than
    the seasonal-naive baseline. Informational: whether the agent measured
    candidates with ``compare_models`` or ``backtest_forecast`` before forecasting.

    Args:
        records: Transcript records.
        horizon: Requested horizon.
        columns: Requested columns.
        max_budget_usd: Budget given to the run.
        history: The history the agent saw (needed for the baseline).
        holdout: The true future values (same columns), if known.
        season: Season length of the baseline.
        data_dir: The server's data directory (to read forecasts returned as a summary).

    Returns:
        A :class:`Verification`.
    """
    from s_transformers_lib import capabilities  # noqa: PLC0415

    checks: list[Check] = []
    init = next((r for r in records if r["type"] == "init"), {})
    status = {s.get("name"): s.get("status") for s in init.get("mcp_servers", [])}
    checks.append(Check("server_connected", status.get(SERVER_NAME) == "connected", f"status={status.get(SERVER_NAME)}"))

    calls = extract_tool_calls(records)
    foreign = sorted({c.name for c in calls if c.name not in TOOLS})
    checks.append(Check("only_stlib_tools", not foreign, f"foreign tools: {foreign}" if foreign else f"{len(calls)} calls"))

    result = next((r for r in reversed(records) if r["type"] == "result"), {})
    finished = result.get("subtype") == "success" and not result.get("is_error")
    checks.append(Check("agent_finished", finished, f"subtype={result.get('subtype')}, turns={result.get('num_turns')}"))
    cost = result.get("total_cost_usd")
    checks.append(Check("within_budget", cost is not None and cost <= max_budget_usd, f"cost=${cost}"))

    forecasts = [c for c in calls if c.name.endswith("__forecast_series") and not c.is_error and c.result]
    checks.append(Check("forecast_made", bool(forecasts), f"{len(forecasts)} successful forecast_series call(s)"))
    if forecasts:
        out = forecasts[-1].result
        model = out.get("model", "")
        trained_id = out.get("trained_model_id")
        try:
            pretrained = capabilities(model).is_pretrained_zeroshot
        except KeyError:
            pretrained = False
        # A forecast must come from a pretrained model or from a model trained with train_model.
        checks.append(Check("usable_model", pretrained or bool(trained_id),
                            f"model={model}" + (f", trained model {trained_id}" if trained_id else ", pretrained")))
        values = forecast_values(out, data_dir)
        shape_ok = sorted(values) == sorted(columns) and all(len(values[c]) == horizon for c in columns if c in values)
        checks.append(Check("forecast_shape", shape_ok, f"columns={sorted(values)}, lengths={[len(v) for v in values.values()]}"))
        finite = shape_ok and all(np.isfinite(values[c]).all() for c in columns)
        checks.append(Check("forecast_finite", finite, "all values finite" if finite else "non-finite or missing values"))
        if holdout is not None and history is not None and finite:
            truth = holdout[columns].to_numpy(dtype=float)[:horizon]
            pred = np.array([values[c] for c in columns], dtype=float).T
            base = _seasonal_naive(history[columns].to_numpy(dtype=float), horizon, season)
            mae, mae_base = float(np.mean(np.abs(truth - pred))), float(np.mean(np.abs(truth - base)))
            checks.append(Check("beats_seasonal_naive", mae < mae_base,
                                f"MAE {mae:.3f} vs seasonal-naive {mae_base:.3f} on the holdout"))
            stamps = out.get("timestamps") or [None]
            first = stamps.get("first") if isinstance(stamps, dict) else stamps[0]  # summary or full list
            dates_ok = first == pd.Timestamp(holdout["date"].iloc[0]).isoformat()
            checks.append(Check("forecast_dates", dates_ok, f"first date {first}"))
        first_forecast = calls.index(forecasts[-1])
        measured = any(c.name.endswith(("__backtest_forecast", "__compare_models")) and not c.is_error
                       for c in calls[:first_forecast])
        checks.append(Check("backtested_before_forecast", measured, "followed the recommended workflow"
                            if measured else "forecast without measuring candidates", required=False))
    return Verification(passed=all(c.passed for c in checks if c.required), checks=checks)


def last_forecast(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The result of the last successful ``forecast_series`` call, or ``None``."""
    forecasts = [c for c in extract_tool_calls(records)
                 if c.name.endswith("__forecast_series") and not c.is_error and c.result]
    return forecasts[-1].result if forecasts else None


def forecast_frame(records: list[dict[str, Any]], data_dir: Path | None = None) -> pd.DataFrame | None:
    """The last successful forecast in the transcript, as a table (``None`` if there is none)."""
    out = last_forecast(records)
    if out is None:
        return None
    if out.get("forecast") is None:  # returned as a summary: the server saved the full table
        return pd.read_csv(Path(data_dir) / out["saved_to"]) if data_dir and out.get("saved_to") else None
    frame = pd.DataFrame(out["forecast"])
    frame.insert(0, "timestamp" if out.get("timestamps") else "step",
                 out["timestamps"] if out.get("timestamps") else range(1, len(frame) + 1))
    return frame


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _versions() -> dict[str, str]:
    """Versions of the pieces of the pipeline, for the summary."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    out = {"python": sys.version.split()[0]}
    for package in ("s-transformers-lib", "claude-agent-sdk", "mcp", "chronos-forecasting", "torch"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            out[package] = "not installed"
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", type=Path, default=HERE / "data" / "store_sales.csv",
                        help="CSV to forecast (default: the demo data).")
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--columns", nargs="+", default=None,
                        help="Columns to forecast (default: every numeric column).")
    parser.add_argument("--task", default=None, help="Task text for the agent (default: a forecasting request).")
    parser.add_argument("--holdout", type=Path, default=None,
                        help="CSV with the true future values (default: the demo holdout when --csv is the demo data).")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: examples/agentic/runs/<time>).")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--max-budget-usd", type=float, default=0.50)
    parser.add_argument("--offline", action="store_true", help="Do not download weights (HF_HUB_OFFLINE=1).")
    parser.add_argument("--api-key-file", type=Path, default=None,
                        help="File holding the Anthropic API key (else ANTHROPIC_API_KEY is used).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the example end to end; return 0 if the verification passed."""
    args = parse_args(argv)
    api_key = args.api_key_file.read_text(encoding="utf-8").strip() if args.api_key_file else None
    if not api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY or pass --api-key-file.", file=sys.stderr)
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.out or HERE / "runs" / stamp).resolve()
    data_dir = out_dir / "data"  # the server sees only a copy of the CSV, never the holdout
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_copy = data_dir / args.csv.name
    shutil.copyfile(args.csv, csv_copy)

    history = pd.read_csv(csv_copy)
    columns = args.columns or [c for c in history.columns if pd.api.types.is_numeric_dtype(history[c])]
    holdout_path = args.holdout
    if holdout_path is None and args.csv.resolve() == (HERE / "data" / "store_sales.csv").resolve():
        holdout_path = HERE / "holdout" / "store_sales_holdout.csv"
    holdout = pd.read_csv(holdout_path) if holdout_path else None

    save_as = f"{args.csv.stem}_forecast.csv"
    prompt = args.task or DEFAULT_TASK.format(csv=args.csv.name, horizon=args.horizon, save_as=save_as)
    if args.columns:
        prompt += f" Forecast only these columns: {', '.join(args.columns)}."

    stderr_lines: list[str] = []
    options = build_options(data_dir, model=args.model, max_turns=args.max_turns, max_budget_usd=args.max_budget_usd,
                            offline=args.offline, api_key=api_key, stderr_lines=stderr_lines)
    started = time.time()
    infrastructure_error = None
    try:
        records = asyncio.run(run_agent(prompt, options, out_dir / "transcript.jsonl"))
    except InfrastructureError as exc:
        infrastructure_error = str(exc)
        records = [json.loads(line) for line in (out_dir / "transcript.jsonl").read_text().splitlines() if line]

    verification = verify_run(records, horizon=args.horizon, columns=columns, max_budget_usd=args.max_budget_usd,
                              history=history, holdout=holdout, data_dir=data_dir)
    frame = forecast_frame(records, data_dir)
    if frame is not None:
        frame.to_csv(out_dir / "forecast.csv", index=False)
    result = next((r for r in reversed(records) if r["type"] == "result"), {})
    summary = {
        "task": prompt,
        "model": args.model,
        "verification": "passed" if verification.passed and not infrastructure_error else "failed",
        "infrastructure_error": infrastructure_error,
        "checks": verification.to_dict()["checks"],
        "chosen_model": (last_forecast(records) or {}).get("model"),
        "tool_calls": [{"name": c.name.split("__")[-1], "input": c.input, "is_error": c.is_error}
                       for c in extract_tool_calls(records)],
        "num_turns": result.get("num_turns"),
        "total_cost_usd": result.get("total_cost_usd"),
        "wall_time_s": round(time.time() - started, 1),
        "final_answer": result.get("result"),
        "versions": _versions(),
        "outputs": {"transcript": "transcript.jsonl", "forecast": "forecast.csv" if frame is not None else None},
        "cli_stderr_tail": stderr_lines[-20:],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"\nverification: {summary['verification']}   cost: ${summary['total_cost_usd']}   turns: {summary['num_turns']}")
    for check in verification.checks:
        mark = "ok " if check.passed else ("-- " if not check.required else "FAIL")
        print(f"  [{mark}] {check.name}: {check.detail}")
    if infrastructure_error:
        print(f"  infrastructure error: {infrastructure_error}")
    print(f"\n{result.get('result') or ''}\n\noutputs in {out_dir}")
    return 0 if summary["verification"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
