# Model families

Under the [unified contract](unified-contract.md), models differ in how they consume the input
window and produce the horizon. Knowing the family explains a model's input requirements.

## Encoder-only

The encoder maps the input window directly to the forecast; there is no autoregressive decoder.
`label_len = 0`. Examples: `patchtst`, `itransformer`, `card`, `timexer`.

## Encoder-decoder (seq2seq)

A decoder consumes a `label_len` slice of the encoder history plus placeholder future steps, often
with calendar **time marks** (`x_mark`, `y_mark`). `label_len > 0`. Examples: `autoformer`,
`informer`, `fedformer`, the vanilla `transformer`.

These families are why dataloaders take a `mode` and `label_len` — see
[Build dataloaders](../how-to/dataloaders.md).

## Frequency / decomposition models

Some models operate in the frequency domain (FFT-based) or decompose trend/seasonality —
`fedformer`, `etsformer`, `autoformer`, `pathformer`. These have specific numerical characteristics
worth noting when profiling.

## Continuous-time / ODE

ContiFormer treats attention as a continuous-time ODE, integrating pairwise interactions across
time steps — expressive but expensive at long context. The library implements it as
`contiformer_fast`, which shares one ODE trajectory per start point: the same model at a fraction of
the cost of the published implementation, which the library does not expose.

## Pretrained / zero-shot foundation models

`chronos2`, `chronos_bolt`, `lag_llama`, `timesfm` and `toto2` wrap official pretrained weights and forecast
zero-shot: `fit()` is a no-op. `check_availability(name)` says whether one can run in your
environment (packages, Python version, downloaded weights).

!!! info "Capabilities as data"
    Each model declares its family and input requirements as `ModelCapabilities` in its
    `config.py`. Read them with `s_transformers_lib.capabilities(name)`, filter with
    `filter_models(...)`, or see them on each model's page.
