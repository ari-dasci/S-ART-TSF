# How to choose a model

The library exposes 31 models: 26 trained from scratch on your data and 5 pretrained foundation
models that forecast without training. Pick one by matching your data and task to the models'
declared capabilities, then **measure** on your own data.

## By data shape

| Your data | Consider |
|---|---|
| No training data or no time to train | pretrained: `chronos2`, `chronos_bolt` (`toto2` needs Python 3.12, which runs every model) |
| Regular multivariate series, long horizon | `patchtst`, `itransformer`, `cats`, `timexer`, `card` |
| Channel-independent / many channels | `patchtst`, `itransformer`, `multipatchformer` |
| A target with external drivers (exogenous covariates) | `timexer` |
| Irregularly sampled series | `contiformer_fast` (observation times in `t`) |
| Calendar time features available | the encoder-decoder family (`autoformer`, `informer`, `fedformer`, ...); nine of them require them |

## Programmatically

The selection logic is available as functions that import no model:

```python
import s_transformers_lib as st

# Filter by declared capability
st.filter_models(lambda c: c.supports_regular_mts and not c.requires_time_marks)
st.filter_models(lambda c: c.is_pretrained_zeroshot)   # ['chronos2', 'chronos_bolt', 'lag_llama', 'timesfm', 'toto2']

# Candidates for a task, each with the reason
task = st.TaskDescriptor(horizon=96, n_channels=7)
for candidate in st.recommend_models(task, top_k=5):
    print(candidate["name"], "-", candidate["why"])

# Only pretrained models that can run in this environment
st.recommend_models(st.TaskDescriptor(horizon=14, zero_shot_only=True), check_availability=True)
```

`recommend_models` orders the candidates by the benchmark ranking that ships with the library
(see [Benchmark ranking](../benchmark/ranking.md)): the short-horizon ranking (M4) for horizons up
to 48 steps, the long-horizon one beyond. Each candidate's `why` names the ranking and the model's
position, and `benchmark` holds its ranks in both scenarios and its measured cost. The benchmark
used public datasets under one common protocol, so confirm the choice on your own series with a
backtest. You can pick the scenario, pass your own leaderboard, or turn the ranking off:

```python
st.recommend_models(task, scenario="long_horizon")
st.recommend_models(task, ranks={"itransformer": 3.1, "patchtst": 3.4, "cats": 5.0})
st.recommend_models(task, scenario=None)   # pretrained first, then alphabetical
```

## Read the model card

```python
card = st.describe_model("chronos_bolt")
card.summary, card.paper, card.selection_hints, card.requirements, card.known_issue
st.check_availability("chronos_bolt")     # packages, Python version, weights in the cache
st.model_config_schema("patchtst")        # every config field with its default and description
```

Each model's page under [Models](../models/) renders the same card.

## Measure on your data

`s_transformers_lib.agent.tools.compare_models` ranks several models on your own CSV: pretrained
models forecast the hidden end of the series, models trained with `train_model` report their
error on the part they held out, and every model gets its error relative to a seasonal-naive
baseline, as a percentage and its bias (`backtest_forecast` does the same for one pretrained
model). It is how the [agentic example](../tutorials/agentic-forecast.md) chooses a model. For
models trained from scratch with the Python API, use a temporal train/validation split (see
[Train & evaluate](../tutorials/train-and-evaluate.md)).
The [Benchmark & Results](../benchmark/results.md) page reports how the models rank on standard
datasets.
