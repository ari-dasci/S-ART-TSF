"""Tests of the agentic example (examples/agentic/).

Three layers, none of which spends money unless explicitly asked:

1. The verifier and the transcript helpers, on synthetic transcripts (no SDK).
2. The agent configuration and a real session that starts Claude Code and the
   MCP server with an invalid API key: the session's ``init`` message proves the
   server connects with exactly its tools, then the API rejects the key (cost 0).
   Needs ``claude-agent-sdk``.
3. A live run with Claude (``live_llm``), only when ``ANTHROPIC_API_KEY`` is set
   AND ``ART_TSF_RUN_LIVE=1``, so that having a key in the environment never
   triggers paid calls by accident.
"""

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "agentic"


def _load(name: str):
    """Import a module of the example by path (examples/ is not a package)."""
    spec = importlib.util.spec_from_file_location(f"agentic_{name}", EXAMPLE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while it executes
    spec.loader.exec_module(module)
    return module


ra = _load("run_agent")
demo = _load("make_demo_data")

HISTORY = pd.read_csv(EXAMPLE / "data" / "store_sales.csv")
HOLDOUT = pd.read_csv(EXAMPLE / "holdout" / "store_sales_holdout.csv")
COLUMNS = ["store_a", "store_b"]


def _transcript(forecast=None, *, model="chronos_bolt", status="connected", cost=0.05, extra_calls=(),
                backtest=True, horizon=14, trained_id=None):
    """Build a synthetic transcript of a run (forecast defaults to the true holdout)."""
    if forecast is None:
        forecast = {c: HOLDOUT[c].tolist()[:horizon] for c in COLUMNS}
    dates = [pd.Timestamp(d).isoformat() for d in HOLDOUT["date"][:horizon]]
    records = [{"type": "init", "mcp_servers": [{"name": "art-tsf", "status": status}], "tools": ra.TOOLS}]
    calls = [("inspect_csv", {"path": "store_sales.csv"}, {"n_rows": 365})]
    if backtest:
        calls.append(("backtest_forecast", {"model": model}, {"errors": {"mean_relative_mae": 0.6}}))
    calls += list(extra_calls)
    calls.append(("forecast_series", {"model": trained_id or model, "horizon": horizon},
                  {"model": model, "trained_model_id": trained_id, "forecast": forecast, "timestamps": dates}))
    for i, (name, args, result) in enumerate(calls):
        tool = name if name.startswith("mcp__") or name in ("Bash",) else f"mcp__art-tsf__{name}"
        records.append({"type": "tool_use", "id": f"t{i}", "name": tool, "input": args})
        records.append({"type": "tool_result", "id": f"t{i}", "is_error": False, "text": json.dumps(result)})
    records.append({"type": "result", "subtype": "success", "is_error": False, "num_turns": 6, "total_cost_usd": cost})
    return records


def _verify(records, **kwargs):
    """verify_run with the demo defaults."""
    return ra.verify_run(records, horizon=14, columns=COLUMNS, max_budget_usd=0.5, history=HISTORY,
                         holdout=HOLDOUT, **kwargs)


def _failed(verification):
    """Names of the failed required checks."""
    return {c.name for c in verification.checks if c.required and not c.passed}


class TestDemoData:
    """The committed demo data is reproducible and the holdout is hidden."""

    def test_demo_files_match_the_generator(self):
        """Regenerating gives the committed files byte for byte (same values)."""
        frame = demo.make_sales(demo.HISTORY_DAYS + demo.HOLDOUT_DAYS)
        pd.testing.assert_frame_equal(frame.iloc[:365].reset_index(drop=True), HISTORY)
        pd.testing.assert_frame_equal(frame.iloc[365:].reset_index(drop=True), HOLDOUT)

    def test_holdout_is_outside_the_server_data_dir(self):
        """The agent's data directory never contains the answer."""
        assert not any("holdout" in p.name for p in (EXAMPLE / "data").rglob("*"))


class TestVerifier:
    """verify_run accepts good runs and names what is wrong in bad ones."""

    def test_good_run_passes(self):
        """A correct forecast from a pretrained model passes every check."""
        result = _verify(_transcript())
        assert result.passed, _failed(result)

    def test_seasonal_naive_forecast_does_not_beat_itself(self):
        """Forecasting the baseline itself fails beats_seasonal_naive."""
        base = {c: np.tile(HISTORY[c].to_numpy()[-7:], 2).tolist() for c in COLUMNS}
        assert _failed(_verify(_transcript(base))) == {"beats_seasonal_naive"}

    @pytest.mark.parametrize(
        "kwargs, failed",
        [
            ({"status": "failed"}, {"server_connected"}),
            ({"model": "patchtst"}, {"usable_model"}),
            ({"cost": 0.9}, {"within_budget"}),
            ({"extra_calls": [("Bash", {"command": "ls"}, {})]}, {"only_art_tsf_tools"}),
        ],
    )
    def test_bad_runs_fail_with_the_right_check(self, kwargs, failed):
        """Each defect fails exactly the check that names it."""
        assert _failed(_verify(_transcript(**kwargs))) == failed

    def test_trained_model_is_usable(self):
        """A forecast from a model trained with train_model passes the model check."""
        result = _verify(_transcript(model="patchtst", trained_id="patchtst-20261015-120000"))
        assert "usable_model" not in _failed(result)

    def test_wrong_shape_and_non_finite_values(self):
        """Short or non-finite forecasts are caught."""
        short = {c: HOLDOUT[c].tolist()[:10] for c in COLUMNS}
        assert "forecast_shape" in _failed(_verify(_transcript(short)))
        nan = {c: [float("nan")] * 14 for c in COLUMNS}
        assert "forecast_finite" in _failed(_verify(_transcript(nan)))

    def test_missing_forecast_and_api_error(self):
        """No forecast_series call, or an error result, fails the run."""
        records = [r for r in _transcript() if "forecast_series" not in json.dumps(r)]
        records[-1] = {"type": "result", "subtype": "error_max_turns", "is_error": True, "total_cost_usd": 0.1}
        assert {"forecast_made", "agent_finished"} <= _failed(_verify(records))

    def test_backtest_is_informational(self):
        """Skipping backtest_forecast is reported but does not fail the run."""
        result = _verify(_transcript(backtest=False))
        assert result.passed
        assert not next(c for c in result.checks if c.name == "backtested_before_forecast").passed

    def test_forecast_frame(self):
        """The host rebuilds forecast.csv from the transcript."""
        frame = ra.forecast_frame(_transcript())
        assert list(frame.columns) == ["timestamp", *COLUMNS] and len(frame) == 14


class TestInitCheck:
    """The host refuses a broken server before paying for a turn."""

    def test_check_init(self):
        """Connected server with exactly its tools: no problems; anything else is reported."""
        assert ra.check_init({"mcp_servers": [{"name": "art-tsf", "status": "connected"}], "tools": ra.TOOLS}) == []
        problems = ra.check_init({"mcp_servers": [{"name": "art-tsf", "status": "failed"}], "tools": ["Bash"]})
        assert len(problems) == 3


def _sdk_available() -> bool:
    """True when claude-agent-sdk is installed."""
    return importlib.util.find_spec("claude_agent_sdk") is not None


@pytest.mark.skipif(not _sdk_available(), reason="needs claude-agent-sdk (pip install 'art-tsf[agent-example]')")
class TestAgentSession:
    """The real configuration and a zero-cost real session."""

    def test_options_are_least_privilege(self, tmp_path):
        """No built-in tools, no user settings, only this server, deny by default, secrets blanked."""
        options = ra.build_options(tmp_path)
        assert options.tools == [] and options.setting_sources == [] and options.strict_mcp_config
        assert options.permission_mode == "dontAsk" and options.allowed_tools == ra.TOOLS
        assert list(options.mcp_servers) == ["art-tsf"]
        env = options.mcp_servers["art-tsf"]["env"]
        assert env["ART_TSF_MCP_DATA_DIR"] == str(tmp_path)
        assert env["ANTHROPIC_API_KEY"] == "" and env["HF_TOKEN"] == ""
        assert options.max_budget_usd == 0.5 and options.max_turns == 16

    def test_session_connects_the_server_without_spending(self, tmp_path):
        """Claude Code starts, the MCP server connects with exactly its tools; the fake key costs nothing."""
        (tmp_path / "data").mkdir()
        HISTORY.to_csv(tmp_path / "data" / "store_sales.csv", index=False)
        options = ra.build_options(tmp_path / "data", api_key="sk-ant-invalid-key-for-tests", offline=True,
                                   max_budget_usd=0.01)
        records = asyncio.run(ra.run_agent("Say hi.", options, tmp_path / "transcript.jsonl"))
        init = next(r for r in records if r["type"] == "init")
        assert {s["name"]: s["status"] for s in init["mcp_servers"]} == {"art-tsf": "connected"}
        assert sorted(init["tools"]) == sorted(ra.TOOLS)
        result = next((r for r in records if r["type"] == "result"), {})
        assert not result.get("total_cost_usd")  # the invalid key is rejected before any paid call
        assert not any(r["type"] == "tool_use" for r in records)


@pytest.mark.live_llm
@pytest.mark.skipif(
    not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ART_TSF_RUN_LIVE") == "1"),
    reason="live run: set ANTHROPIC_API_KEY and ART_TSF_RUN_LIVE=1 (costs up to $0.50)",
)
def test_live_agent_forecasts_the_demo_data(tmp_path):
    """A real agent forecasts the demo CSV and the host verifies it against the holdout."""
    code = ra.main(["--out", str(tmp_path), "--offline"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert code == 0, json.dumps(summary["checks"], indent=2)
    assert summary["verification"] == "passed"
    assert (tmp_path / "forecast.csv").is_file()
