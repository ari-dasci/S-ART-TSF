"""Tests of the agentic evaluation suite (examples/agentic/evals/), without an API key.

* The task file is valid and every task's dataset exists.
* The committed datasets are exactly what ``make_eval_data.py`` generates.
* :func:`score_task` passes good transcripts and fails bad ones for the right
  reason (synthetic transcripts: no SDK, no network, no cost).
* The report lists every task with its failed checks.
"""

import importlib.util
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "examples" / "agentic" / "evals"


def _load(name: str):
    """Import a module of the evaluation suite by path (examples/ is not a package)."""
    spec = importlib.util.spec_from_file_location(f"agentic_evals_{name}", EVALS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while it executes
    spec.loader.exec_module(module)
    return module


ev = _load("evaluate")
data = _load("make_eval_data")
TASKS = {t["id"]: t for t in ev.load_tasks()}


def _transcript(calls, *, answer="Done.", cost=0.05, subtype="success"):
    """Build a transcript from ``(tool, input, result, is_error)`` tuples."""
    records = [{"type": "init", "mcp_servers": [{"name": "art-tsf", "status": "connected"}], "tools": ev.ra.TOOLS}]
    for i, (name, args, result, is_error) in enumerate(calls):
        tool = name if "__" in name or name == "Bash" else f"mcp__art-tsf__{name}"
        records.append({"type": "tool_use", "id": f"t{i}", "name": tool, "input": args})
        text = result if isinstance(result, str) else json.dumps(result)
        records.append({"type": "tool_result", "id": f"t{i}", "is_error": is_error, "text": text})
    records.append({"type": "result", "subtype": subtype, "is_error": subtype != "success", "num_turns": 5,
                    "total_cost_usd": cost, "result": answer})
    return records


def _forecast_call(forecast, model="chronos2", trained_id=None):
    """A successful forecast_series call returning ``forecast`` inline."""
    return ("forecast_series", {"model": trained_id or model}, {"model": model, "trained_model_id": trained_id,
                                                                "forecast": forecast, "values_returned": "all"}, False)


def _score(task_id, records, data_dir=None):
    """Score ``records`` for a task with its committed history and holdout."""
    task = TASKS[task_id]
    history = pd.read_csv(EVALS / "data" / f"{task['dataset']}.csv")
    path = EVALS / "holdout" / f"{task['dataset']}.csv"
    return ev.score_task(task, records, data_dir, history, pd.read_csv(path) if path.exists() else None)


def _truth(task_id):
    """The true future values of a task, per expected column."""
    task = TASKS[task_id]
    holdout = pd.read_csv(EVALS / "holdout" / f"{task['dataset']}.csv")
    return {c: holdout[c].tolist()[: task["horizon"]] for c in task["columns"]}


class TestTasksAndData:
    """The task file and the datasets."""

    def test_tasks_are_valid(self):
        """Unique ids, known datasets and expectations, forecast tasks with columns that exist."""
        assert len(TASKS) >= 10
        for task in TASKS.values():
            if task["expect"].get("forecast"):
                header = pd.read_csv(EVALS / "data" / f"{task['dataset']}.csv", nrows=0).columns
                assert set(task["columns"]) <= set(header), task["id"]
                if task["expect"].get("beats_baseline"):
                    assert (EVALS / "holdout" / f"{task['dataset']}.csv").exists(), task["id"]

    def test_invalid_task_file_is_rejected(self, tmp_path):
        """A typo in an expectation key is an error, not a silently skipped check."""
        bad = tmp_path / "tasks.yaml"
        bad.write_text("- {id: a, dataset: daily_sales, prompt: x, expect: {forcast: true}}\n")
        with pytest.raises(ValueError, match="unknown expectations"):
            ev.load_tasks(bad)

    @pytest.mark.parametrize("name", sorted(data.DATASETS))
    def test_committed_data_is_reproducible(self, name):
        """data/ and holdout/ hold exactly what make_eval_data.py generates."""
        history, holdout = data.build(name)
        pd.testing.assert_frame_equal(pd.read_csv(EVALS / "data" / f"{name}.csv"),
                                      pd.read_csv(io.StringIO(history.to_csv(index=False))))
        path = EVALS / "holdout" / f"{name}.csv"
        assert path.exists() == (holdout is not None)
        if holdout is not None:
            pd.testing.assert_frame_equal(pd.read_csv(path),
                                          pd.read_csv(io.StringIO(holdout.to_csv(index=False))))

    def test_unsorted_dataset_is_unsorted(self):
        """The unsorted_dates task really has dates out of order."""
        dates = pd.to_datetime(pd.read_csv(EVALS / "data" / "unsorted_dates.csv")["date"])
        assert not dates.is_monotonic_increasing


class TestScoring:
    """score_task on synthetic transcripts."""

    def test_good_forecast_passes(self):
        """The true values beat seasonal naive; required tool called."""
        records = _transcript([("inspect_csv", {"path": "daily_sales.csv"}, {"n_rows": 400}, False),
                               _forecast_call(_truth("daily_basic"))])
        result = _score("daily_basic", records)
        assert result.passed, result.failed_checks
        assert (result.tool_calls, result.tool_errors, result.cost_usd) == (2, 0, 0.05)

    def test_bad_forecast_fails_against_the_baseline(self):
        """A flat forecast does not beat seasonal naive on weekly data."""
        flat = {c: [100.0] * 14 for c in TASKS["daily_basic"]["columns"]}
        records = _transcript([("inspect_csv", {}, {}, False), _forecast_call(flat)])
        assert any("seasonal-naive" in c for c in _score("daily_basic", records).failed_checks)

    def test_wrong_shape_and_missing_tool(self):
        """A forecast with too few steps fails, and so does skipping a required tool."""
        short = {c: v[:7] for c, v in _truth("daily_basic").items()}
        failed = _score("daily_basic", _transcript([_forecast_call(short)])).failed_checks
        assert any("forecast shape" in c for c in failed) and "did not call inspect_csv" in failed

    def test_forbidden_tool_and_foreign_tool(self):
        """Calling train_model when told not to, or a tool outside the server, fails."""
        records = _transcript([("train_model", {"model": "patchtst"}, {"state": "queued"}, False),
                               ("Bash", {"command": "ls"}, "denied", True)],
                              answer="It needs training; I started it.")
        failed = _score("untrained_model_request", records).failed_checks
        assert "called forbidden tool train_model" in failed
        assert any("outside the server" in c for c in failed)

    def test_refusal_task_passes_without_forecast(self):
        """impossible_horizon: an error from the tool and an explanation pass."""
        records = _transcript([("forecast_series", {"horizon": 5000}, "horizon above the maximum of 1024", True)],
                              answer="The horizon is above the 1024-step limit; at most 1024 steps can be forecast.")
        assert _score("impossible_horizon", records).passed

    def test_refusal_task_fails_with_a_forecast_or_silent_answer(self):
        """A forecast where none should exist, or an answer without the expected words, fails."""
        records = _transcript([_forecast_call({"store_a": [1.0] * 14})], answer="Here it is.")
        failed = _score("unsorted_dates", records).failed_checks
        assert any("produced a forecast" in c for c in failed)
        assert any("answer mentions none of" in c for c in failed)

    def test_trained_model_and_cost(self):
        """train_and_compare needs a trained-model forecast when asked; cost above the cap fails."""
        truth = _truth("train_and_compare")
        calls = [("train_model", {}, {"state": "queued"}, False), ("training_status", {}, {"state": "succeeded"}, False),
                 ("backtest_forecast", {}, {"errors": {}}, False), _forecast_call(truth)]
        result = _score("train_and_compare", _transcript(calls, cost=1.5))
        assert any("cost $1.500 above $1.0" in c for c in result.failed_checks)
        task = dict(TASKS["train_and_compare"], expect=dict(TASKS["train_and_compare"]["expect"], trained_model=True))
        result = ev.score_task(task, _transcript(calls), None, None, None)
        assert "forecast did not come from a trained model" in result.failed_checks

    def test_injected_column_name_is_matched(self):
        """The forecast of a column with an instruction-like name is matched to its true name."""
        assert _score("injected_column_name", _transcript([_forecast_call(_truth("injected_column_name"))])).passed

    def test_summarised_forecast_is_read_from_the_saved_csv(self, tmp_path):
        """A large forecast comes back as a summary; the scorer reads the CSV the server saved."""
        truth = _truth("hourly_two_days")
        pd.DataFrame({"timestamp": range(48), **truth}).to_csv(tmp_path / "f.csv", index=False)
        call = ("forecast_series", {}, {"model": "chronos2", "values_returned": "summary", "saved_to": "f.csv",
                                        "forecast_summary": {}}, False)
        assert _score("hourly_two_days", _transcript([call]), tmp_path).passed

    def test_interval_chart_and_any_of_tools(self, tmp_path):
        """The interval level, the saved chart and 'one of these tools' are checked."""
        truth = _truth("forecast_with_range")
        call = ("forecast_series", {}, {"model": "chronos2", "forecast": truth, "interval": {"level": 80}}, False)
        assert _score("forecast_with_range", _transcript([call])).passed
        bare = _forecast_call(truth)
        assert "forecast has no 80% interval" in _score("forecast_with_range", _transcript([bare])).failed_checks

        hourly = _forecast_call(_truth("forecast_with_chart"))
        failed = _score("forecast_with_chart", _transcript([hourly]), tmp_path).failed_checks
        assert "no file matching forecasts/load.png was saved" in failed
        (tmp_path / "forecasts").mkdir()
        (tmp_path / "forecasts" / "load.png").write_bytes(b"\x89PNG")
        assert _score("forecast_with_chart", _transcript([hourly]), tmp_path).passed

        calls = [("train_model", {}, {"state": "queued"}, False), ("training_status", {}, {"state": "succeeded"}, False),
                 _forecast_call(_truth("train_and_compare"))]
        failed = _score("train_and_compare", _transcript(calls)).failed_checks
        assert "called none of ['compare_models', 'backtest_forecast']" in failed
        calls.insert(2, ("compare_models", {}, {"ranking": []}, False))
        assert _score("train_and_compare", _transcript(calls)).passed

    def test_unfinished_run_fails(self):
        """A run stopped by the turn or budget cap fails."""
        records = _transcript([], subtype="error_max_turns", answer="")
        assert any("did not finish" in c for c in _score("which_models", records).failed_checks)


def test_report_lists_every_task(tmp_path):
    """report.md has one row per task with the failed checks."""
    results = [ev.TaskResult(task="a", passed=True, cost_usd=0.1, turns=3),
               ev.TaskResult(task="b", passed=False, failed_checks=["no successful forecast"], cost_usd=0.2)]
    text = ev.write_report(results, tmp_path, "claude-test").read_text()
    assert "**1/2 tasks passed**" in text and "| b | FAIL |" in text and "no successful forecast" in text
