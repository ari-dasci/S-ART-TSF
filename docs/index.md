# s-transformers-lib

A unified toolkit of **state-of-the-art transformer models for time-series forecasting**, exposed
through a single, consistent API.

Every model, 31 in all, from classic encoder-decoder transformers to continuous-time ODE attention
and pretrained foundation models, is created, trained, and queried the same way:

```python
from s_transformers_lib.models import create_model
from s_transformers_lib.interfaces.forecasting import ForecastInput, TrainingConfig

model = create_model("patchtst", config={"d_model": 256, "n_heads": 8, "d_ff": 512})
model.fit(train_data, val_data, training=TrainingConfig(epochs=10, device="cuda"))

output = model.predict(ForecastInput(x=x_tensor, x_mark=mark_tensor))
output.prediction  # (batch, pred_len, channels)
```

## Where to go next

<div class="grid cards" markdown>

- :material-rocket-launch: **[Tutorials](tutorials/first-forecast.md)** — learn by doing: your first
  forecast, then a full train-and-evaluate loop.
- :material-tools: **[How-to guides](how-to/choose-a-model.md)** — accomplish a task: choose a model,
  add a new one, use normalization, build dataloaders.
- :material-book-open-variant: **[Explanation](explanation/unified-contract.md)** — understand the
  design: the unified contract and the model families.
- :material-api: **[API Reference](reference/)** — every public symbol, generated from the source.
- :material-cube-outline: **[Models](models/)** — one page per model: card, API, and demo.
- :material-robot-outline: **[Forecast with an AI agent](tutorials/agentic-forecast.md)** — let Claude
  (or any MCP client) use the library through its MCP server.
- :material-chart-box: **[Benchmark & Results](benchmark/results.md)** — how the models rank on
  long-term and M4 forecasting.

</div>

## Install

```bash
pip install "s-transformers-lib @ git+https://github.com/ari-dasci/S-TransformerTS.git"
# with extras, e.g.:
pip install "s-transformers-lib[pretrained,agent] @ git+https://github.com/ari-dasci/S-TransformerTS.git"
```

The package is not on PyPI yet; once it is, `pip install s-transformers-lib` (and
`pip install "s-transformers-lib[<extras>]"`) will do the same.

Optional extras:

| Extra | For |
|---|---|
| `pretrained` | the pretrained foundation models (`chronos2`, `chronos_bolt`, `lag_llama`) |
| `agent` | the MCP server for AI agents (`s-transformers-mcp`) |
| `agent-example` | the agentic example: `agent` + `pretrained` + the Claude Agent SDK |
| `docs` | building this site |
| `test` | running the test suite |
