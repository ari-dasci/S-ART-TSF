"""Contract tests of the MCP server, through a real MCP client and without an LLM.

What an agent sees is checked exactly: the tool names, their input schemas and
annotations, the resources, the prompt, the error messages, the sandbox and,
when Chronos-Bolt's weights are cached, a real forecast. Most tests connect the
client to the server in-process (``mcp.Client(server)``); one launches the server
as a subprocess over stdio, the way Claude Code and the Agent SDK do.

Skipped when the ``agent`` extra (``mcp``) is not installed.
"""

import asyncio
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

def _mcp_major() -> int:
    """Installed mcp major version (0 if absent). mcp has no usable __version__."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    try:
        return int(version("mcp").split(".")[0])
    except PackageNotFoundError:
        return 0


if _mcp_major() < 2:
    pytest.skip("needs the 'agent' extra (mcp >= 2.3)", allow_module_level=True)

from mcp import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402

from s_transformers_lib import check_availability, list_models  # noqa: E402
from s_transformers_lib.agent import mcp_server, tools  # noqa: E402


@pytest.fixture(autouse=True)
def _no_audit_log(monkeypatch):
    """Keep tests that use no data directory from writing an audit log into the CWD."""
    monkeypatch.setenv(mcp_server.AUDIT_ENV, "off")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A data directory with a daily sales CSV (two stores, weekly pattern)."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=140, freq="D")
    weekly = np.array([100, 110, 115, 112, 130, 170, 150], dtype=float)
    frame = pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "store_a": np.tile(weekly, 20)[:140] + rng.normal(0, 3, 140),
        "store_b": np.tile(weekly * 0.5, 20)[:140] + rng.normal(0, 2, 140),
    })
    frame.to_csv(tmp_path / "sales.csv", index=False)
    monkeypatch.setenv(tools.DATA_DIR_ENV, str(tmp_path))
    return tmp_path


def _run(coro):
    """Run a coroutine to completion (no async test plugin needed)."""
    return asyncio.run(coro)


async def _session(fn):
    """Open an in-process client session and run ``fn(client)``."""
    async with Client(mcp_server.mcp) as client:
        return await fn(client)


def _payload(result):
    """The JSON payload of a successful tool result."""
    assert not result.is_error, result.content[0].text
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


class TestSurface:
    """What the agent is offered."""

    def test_exact_tool_set(self):
        """The server exposes exactly the documented tools, each with a description."""
        listed = _run(_session(lambda c: c.list_tools())).tools
        assert sorted(t.name for t in listed) == sorted(mcp_server.TOOL_NAMES)
        assert all(t.description and len(t.description) > 30 for t in listed)

    def test_schemas_carry_bounds(self):
        """Published input schemas include the validation bounds."""
        listed = {t.name: t for t in _run(_session(lambda c: c.list_tools())).tools}
        horizon = listed["forecast_series"].input_schema["properties"]["horizon"]
        assert horizon["minimum"] == 1 and horizon["maximum"] == tools.LIMITS["max_horizon"]
        assert set(listed["forecast_series"].input_schema["required"]) == {"model", "horizon"}
        fill = listed["backtest_forecast"].input_schema["properties"]["fill_missing"]
        assert set(fill["enum"]) == {"linear", "ffill", "error"}

    def test_read_only_annotations(self):
        """Only the tools that write (forecast files, trained models) or stop jobs are not read-only."""
        listed = _run(_session(lambda c: c.list_tools())).tools
        writable = {t.name for t in listed if not t.annotations.read_only_hint}
        assert writable == {"forecast_series", "train_model", "update_trained_model", "cancel_training"}
        destructive = {t.name for t in listed if t.annotations.destructive_hint}
        assert destructive == {"cancel_training"}

    def test_resources_and_prompt(self):
        """The model list, a model card and the capability matrix are readable; the prompt renders."""

        async def check(client):
            static = {str(r.uri) for r in (await client.list_resources()).resources}
            assert {"stlib://models", "stlib://capabilities"} <= static
            templates = {t.uri_template for t in (await client.list_resource_templates()).resource_templates}
            assert "stlib://models/{name}" in templates
            card = json.loads((await client.read_resource("stlib://models/chronos_bolt")).contents[0].text)
            assert card["name"] == "chronos_bolt"
            caps = json.loads((await client.read_resource("stlib://capabilities")).contents[0].text)
            assert len(caps) == len(list_models())
            prompt = await client.get_prompt("forecast_csv_workflow", {"path": "sales.csv", "horizon": "14"})
            assert "backtest_forecast" in prompt.messages[0].content.text

        _run(_session(check))

    def test_server_instructions(self):
        """The initialize result carries the workflow instructions."""
        assert "backtest_forecast" in mcp_server.INSTRUCTIONS and "never invent" in mcp_server.INSTRUCTIONS.lower()


class TestErrorsAndSandbox:
    """Errors reach the agent with actionable messages."""

    def _call(self, name, args):
        return _run(_session(lambda c: c.call_tool(name, args)))

    def test_unknown_model_suggests(self):
        """A typo returns an error that suggests the right name."""
        result = self._call("describe_model", {"name": "chronos_bollt"})
        assert result.is_error and "chronos_bolt" in result.content[0].text

    def test_untrained_model_is_refused(self, data_dir):
        """forecast_series refuses models that need training and explains why."""
        result = self._call("forecast_series", {"model": "patchtst", "horizon": 7, "path": "sales.csv"})
        text = result.content[0].text
        assert result.is_error and "no pretrained weights" in text and "What to do:" in text

    def test_path_traversal_is_refused(self, data_dir):
        """Reading outside the data directory is refused."""
        result = self._call("inspect_csv", {"path": "../../etc/passwd"})
        assert result.is_error and "outside the data directory" in result.content[0].text

    def test_schema_validation_rejects_bad_horizon(self, data_dir):
        """Arguments outside the published bounds are rejected before the tool runs."""
        result = self._call("forecast_series", {"model": "chronos_bolt", "horizon": 0, "path": "sales.csv"})
        assert result.is_error

    def test_inspect_csv_returns_metadata(self, data_dir):
        """inspect_csv works through the protocol."""
        info = _payload(self._call("inspect_csv", {"path": "sales.csv"}))
        assert info["frequency"] == "D" and info["numeric_columns"] == ["store_a", "store_b"]


def _bolt_ready() -> bool:
    """True when Chronos-Bolt can really run here (package + cached weights)."""
    return check_availability("chronos_bolt").can_forecast_zero_shot


@pytest.mark.pretrained_weights
@pytest.mark.skipif(not _bolt_ready(), reason="chronos_bolt weights or package not available")
class TestRealInference:
    """End-to-end forecasts with the real Chronos-Bolt weights (CPU is enough)."""

    def test_forecast_is_finite_deterministic_and_beats_baseline(self, data_dir):
        """Real forecast: right shape, finite, repeatable, and better than seasonal naive in a backtest."""

        async def check(client):
            args = {"model": "chronos_bolt", "horizon": 14, "path": "sales.csv", "save_as": "out.csv"}
            first = _payload(await client.call_tool("forecast_series", args))
            second = _payload(await client.call_tool("forecast_series", args))
            backtest = _payload(await client.call_tool(
                "backtest_forecast", {"model": "chronos_bolt", "path": "sales.csv", "horizon": 14, "n_windows": 2}))
            return first, second, backtest

        first, second, backtest = _run(_session(check))
        values = np.array([first["forecast"]["store_a"], first["forecast"]["store_b"]])
        assert values.shape == (2, 14) and np.isfinite(values).all()
        assert first["forecast"] == second["forecast"]  # deterministic
        assert (data_dir / "forecasts" / "out.csv").is_file()
        assert first["timestamps"][0].startswith("2025-05-21")
        # Store A averages ~130: a sensible forecast stays in the observed range.
        assert 80 < float(np.mean(values[0])) < 190
        assert backtest["errors"]["mean_relative_mae"] < 1.0, backtest["errors"]

    def test_interval_comparison_and_chart(self, data_dir):
        """Real quantiles: the 80% interval holds the median; coverage is measured; the chart is written."""

        async def check(client):
            fc = _payload(await client.call_tool("forecast_series", {
                "model": "chronos_bolt", "horizon": 14, "path": "sales.csv", "interval_level": 80,
                "plot_as": "sales.png"}))
            cmp = _payload(await client.call_tool("compare_models", {
                "models": ["chronos_bolt"], "path": "sales.csv", "horizon": 14, "n_windows": 3,
                "interval_level": 80}))
            return fc, cmp

        fc, cmp = _run(_session(check))
        for col in ("store_a", "store_b"):
            lower, point, upper = (np.array(fc["interval"][k][col]) if k != "point" else np.array(fc["forecast"][col])
                                   for k in ("lower", "point", "upper"))
            assert (lower <= point).all() and (point <= upper).all() and (upper > lower).any()
        row = cmp["ranking"][0]
        # 84 hidden values; an 80% interval that covers less than half of them would be badly calibrated.
        assert 0.5 <= row["interval_coverage"] <= 1.0, row
        assert row["mean_relative_mae"] < 1.0 and row["mean_percent_error"] is not None
        assert (data_dir / "forecasts" / "sales.png").read_bytes()[:4] == b"\x89PNG"


def test_stdio_subprocess_lists_tools(data_dir):
    """The server starts as a subprocess (as Claude Code / the Agent SDK launch it) and lists its tools."""
    env = {**os.environ, tools.DATA_DIR_ENV: str(data_dir), "HF_HUB_OFFLINE": "1"}
    env.pop("HF_TOKEN", None)
    params = StdioServerParameters(command=sys.executable, args=["-m", "s_transformers_lib.agent.mcp_server"], env=env)

    async def check():
        async with Client(params, read_timeout_seconds=120) as client:
            names = sorted(t.name for t in (await client.list_tools()).tools)
            info = _payload(await client.call_tool("inspect_csv", {"path": "sales.csv"}))
            return names, info

    names, info = _run(check())
    assert names == sorted(mcp_server.TOOL_NAMES)
    assert info["n_rows"] == 140
