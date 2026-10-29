# How to choose a model

The library exposes 32 models: 27 trained from scratch on your data and 5 pretrained foundation
models that forecast without training. Pick one by matching your data and task to the models'
declared capabilities, then **measure** on your own data.

## By data shape

| Your data | Consider |
|---|---|
| No training data or no time to train | pretrained: `chronos2`, `chronos_bolt` (`toto2` needs Python 3.12, which runs every model) |
| Regular multivariate series, long horizon | `patchtst`, `itransformer`, `cats`, `timexer`, `card` |
| Channel-independent / many channels | `patchtst`, `itransformer`, `multipatchformer` |
| A target with external drivers (exogenous covariates) | `timexer` |
| Irregularly sampled series | `tpatchgnn` |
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

Without benchmark ranks, `recommend_models` orders candidates by a convention (pretrained first,
then alphabetical) and says so in `why`: **it is not an accuracy ranking**. Pass the leaderboard
of a benchmark to order by measured accuracy:

```python
st.recommend_models(task, ranks={"itransformer": 3.1, "patchtst": 3.4, "cats": 5.0})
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
