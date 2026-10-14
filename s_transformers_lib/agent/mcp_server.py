"""MCP server: lets any MCP client (Claude Code, Claude Desktop, the Claude Agent
SDK, ...) use the library as a set of forecasting tools.

Install and run::

    pip install "s-transformers-lib[agent,pretrained]"
    s-transformers-mcp                      # or: python -m s_transformers_lib.agent.mcp_server

The server speaks MCP over stdio. It is a thin layer over
:mod:`s_transformers_lib.agent.tools`: every tool here validates its arguments
(the JSON Schema it publishes carries the same bounds), calls the function of the
same name there and turns an :class:`~s_transformers_lib.agent.tools.AgentToolError`
into an MCP tool error whose message the agent can act on. Unexpected exceptions
reach the agent only as "error executing tool" (details go to stderr).

Tools: ``list_models``, ``describe_model``, ``recommend_models``,
``inspect_csv``, ``backtest_forecast``, ``forecast_series``.
Resources: ``stlib://models``, ``stlib://models/{name}``, ``stlib://capabilities``.
Prompt: ``forecast_csv_workflow``.

Environment:

* ``STLIB_MCP_DATA_DIR``: the only directory the server reads CSV files from
  (default: the working directory); forecasts are saved under its ``forecasts/``.
* ``STLIB_MCP_DEVICE``: force ``cpu`` / ``cuda`` (default: CUDA when available).
* ``HF_HUB_OFFLINE=1``: never download weights (use the local cache only).
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from dataclasses import asdict
from typing import Annotated, Any, Callable, Literal, TypeVar

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp_types import ToolAnnotations
except ImportError as exc:  # pragma: no cover - depends on the optional extra
    raise ImportError(
        "The MCP server needs the 'agent' extra (mcp >= 2.3): pip install 's-transformers-lib[agent]'"
    ) from exc
from pydantic import Field

from .. import __version__
from ..interfaces.capabilities import load_capabilities
from . import tools
from .tools import LIMITS, AgentToolError

logger = logging.getLogger("s_transformers_lib.agent")

#: Exact set of tools the server exposes (the contract test checks it).
TOOL_NAMES = tools.TOOL_NAMES

INSTRUCTIONS = """\
Time-series forecasting with s-transformers-lib (32 transformer models; 4 are pretrained
foundation models that forecast without training).
Recommended workflow for a CSV:
1. inspect_csv(path) to learn the columns, the date column and the frequency.
2. recommend_models(horizon, n_channels) to get pretrained candidates that can run here.
3. backtest_forecast(model, path, horizon) for 2-3 candidates; prefer the lowest mean_relative_mae
   (below 1 beats a seasonal-naive baseline).
4. forecast_series(model, horizon, path, save_as=...) with the best one.
Rules: never invent or edit forecast numbers; report them as returned. Paths are relative to the
server's data directory. Models that need training are refused: training goes through the Python API.
"""

_F = TypeVar("_F", bound=Callable[..., Any])

# WARNING keeps importing this module quiet (MCPServer configures logging on
# construction); main() turns this package's own logger up to INFO.
mcp = MCPServer("s-transformers-lib", instructions=INSTRUCTIONS, version=__version__, log_level="WARNING")


def _guarded(fn: _F) -> _F:
    """Make a tool's errors agent-readable, keeping its signature for the schema.

    :class:`AgentToolError` becomes an MCP ``ToolError``, whose message reaches
    the agent. Other exceptions are logged to stderr and re-raised; the client
    then only sees a generic "error executing tool". (Stray ``print`` calls
    cannot corrupt the protocol: mcp >= 2.3 diverts file descriptor 1 to stderr
    and writes the protocol to a private duplicate.)
    """

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        """Call the wrapped tool, turning AgentToolError into an MCP ToolError."""
        try:
            return fn(*args, **kwargs)
        except AgentToolError as exc:
            raise ToolError(str(exc)) from exc
        except Exception:
            logger.exception("tool %s failed", fn.__name__)
            raise

    return call  # type: ignore[return-value]


_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

ModelName = Annotated[str, Field(description="Model name or alias, e.g. 'chronos_bolt'.", min_length=1, max_length=64)]
CsvPath = Annotated[str, Field(description="CSV path relative to the server's data directory.", min_length=1, max_length=512)]
Horizon = Annotated[int, Field(description="Number of future steps.", ge=1, le=LIMITS["max_horizon"])]
Columns = Annotated[
    list[str] | None,
    Field(description="Numeric columns to use (default: all numeric columns).", max_length=LIMITS["max_columns"]),
]
TimestampColumn = Annotated[str | None, Field(description="Date column; detected automatically when omitted.")]
ContextLength = Annotated[
    int | None, Field(description="History given to the model (default: as much as it accepts).", ge=LIMITS["min_history"])
]
FillMissing = Annotated[
    Literal["linear", "ffill", "error"], Field(description="How to treat missing values in the history.")
]


# --- Tools -----------------------------------------------------------------


@mcp.tool(title="List models", annotations=_READ_ONLY)
@_guarded
def list_models(
    pretrained_only: Annotated[bool, Field(description="Only list pretrained (zero-shot) models.")] = False,
) -> dict[str, Any]:
    """List the library's models: family, one-line summary, whether it is pretrained and whether it can forecast here."""
    return tools.list_models(pretrained_only=pretrained_only)


@mcp.tool(title="Describe a model", annotations=_READ_ONLY)
@_guarded
def describe_model(
    name: ModelName,
    include_config_schema: Annotated[bool, Field(description="Also return the config JSON Schema (long).")] = False,
) -> dict[str, Any]:
    """Return a model's card: capabilities, summary, paper, when to use it, requirements and availability here."""
    return tools.describe_model(name, include_config_schema=include_config_schema)


@mcp.tool(title="Recommend models", annotations=_READ_ONLY)
@_guarded
def recommend_models(
    horizon: Horizon,
    n_channels: Annotated[int | None, Field(description="Series forecast together (1 = univariate).", ge=1)] = None,
    univariate: bool = False,
    exogenous: Annotated[bool, Field(description="External covariates must be used.")] = False,
    irregular: Annotated[bool, Field(description="Observations are irregularly spaced.")] = False,
    zero_shot_only: Annotated[bool, Field(description="Only pretrained models that can run here.")] = True,
    top_k: Annotated[int, Field(ge=1, le=32)] = 5,
) -> dict[str, Any]:
    """Recommend models for a task, each with the reason. The order is not an accuracy ranking: measure with backtest_forecast."""
    return tools.recommend_models(horizon, n_channels=n_channels, univariate=univariate, exogenous=exogenous,
                                  irregular=irregular, zero_shot_only=zero_shot_only, top_k=top_k)


@mcp.tool(title="Inspect a CSV", annotations=_READ_ONLY)
@_guarded
def inspect_csv(path: CsvPath, timestamp_column: TimestampColumn = None) -> dict[str, Any]:
    """Describe a CSV without returning its values: rows, columns, missing values, date column, frequency, season length."""
    return tools.inspect_csv(path, timestamp_column=timestamp_column)


@mcp.tool(title="Backtest a forecast", annotations=_READ_ONLY)
@_guarded
def backtest_forecast(
    model: ModelName,
    path: CsvPath,
    horizon: Horizon,
    columns: Columns = None,
    timestamp_column: TimestampColumn = None,
    n_windows: Annotated[int, Field(description="Consecutive hidden blocks.", ge=1, le=LIMITS["max_backtest_windows"])] = 1,
    context_length: ContextLength = None,
    fill_missing: FillMissing = "linear",
) -> dict[str, Any]:
    """Hide the last `horizon` points, forecast them with a pretrained model and report MAE/RMSE against a seasonal-naive baseline (relative_mae < 1 beats it)."""
    return tools.backtest_forecast(model, path, horizon, columns=columns, timestamp_column=timestamp_column,
                                   n_windows=n_windows, context_length=context_length, fill_missing=fill_missing)


@mcp.tool(
    title="Forecast series",
    annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False),
)
@_guarded
def forecast_series(
    model: ModelName,
    horizon: Horizon,
    path: Annotated[str | None, Field(description="CSV path relative to the data directory (or use `series`).")] = None,
    series: Annotated[
        dict[str, list[float]] | None, Field(description="Inline data {column: [numbers]} for small inputs (or use `path`).")
    ] = None,
    columns: Columns = None,
    timestamp_column: TimestampColumn = None,
    context_length: ContextLength = None,
    fill_missing: FillMissing = "linear",
    save_as: Annotated[
        str | None, Field(description="Save the forecast as forecasts/<save_as> (a .csv file name).", max_length=104)
    ] = None,
) -> dict[str, Any]:
    """Forecast the next `horizon` steps with a pretrained model, in the input's units, with future dates when the CSV has a regular date column."""
    return tools.forecast_series(model, horizon, path=path, series=series, columns=columns,
                                 timestamp_column=timestamp_column, context_length=context_length,
                                 fill_missing=fill_missing, save_as=save_as)


# --- Resources -------------------------------------------------------------


@mcp.resource("stlib://models", mime_type="application/json")
def models_resource() -> str:
    """Every model with its family, summary and whether it is pretrained."""
    return json.dumps(tools.list_models()["models"], indent=2)


@mcp.resource("stlib://models/{name}", mime_type="application/json")
def model_card_resource(name: str) -> str:
    """The model card of ``name`` (without the config schema)."""
    try:
        return json.dumps(tools.describe_model(name), indent=2, default=str)
    except AgentToolError as exc:
        raise ToolError(str(exc)) from exc


@mcp.resource("stlib://capabilities", mime_type="application/json")
def capabilities_resource() -> str:
    """The declared capability matrix of all models."""
    return json.dumps({n: asdict(c) for n, c in load_capabilities().items()}, indent=2)


# --- Prompt ----------------------------------------------------------------


@mcp.prompt(title="Forecast a CSV")
def forecast_csv_workflow(path: str, horizon: str = "14", columns: str = "") -> str:
    """A ready-made request that walks an agent through inspect -> recommend -> backtest -> forecast."""
    target = f" for the columns {columns}" if columns else ""
    return (
        f"Forecast the next {horizon} steps of {path}{target}. First call inspect_csv. Then "
        f"recommend_models with the horizon and the number of columns, backtest_forecast the top 2-3 "
        f"candidates, and forecast_series with the lowest mean_relative_mae, saving it with save_as. "
        f"Report the chosen model, its backtest error against the baseline and where the file was saved. "
        f"Never invent or modify numbers."
    )


def main() -> None:
    """Entry point of ``s-transformers-mcp``: serve over stdio."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    logger.setLevel(logging.INFO)
    mcp.run()


if __name__ == "__main__":
    main()
