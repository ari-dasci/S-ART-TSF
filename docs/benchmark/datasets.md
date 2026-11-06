# Datasets

This page describes every dataset used to evaluate the library: the long-horizon and short-horizon
benchmarks behind the [ranking](ranking.md), and the datasets of the agentic case study of the
accompanying article. **None of them is redistributed with the library.** Each is public and must be
obtained from its source, under that source's terms.

## Long-horizon benchmark

Nine standard multivariate datasets, in the preprocessed CSV versions that the long-horizon
forecasting literature shares (the collection distributed with
[Time-Series-Library](https://github.com/thuml/Time-Series-Library), introduced with Autoformer).
The ranking uses the seven *core* datasets, which every model completed. Electricity and traffic are
*supplementary*: with 321 and 862 channels they exceed the GPU memory or the time limit of some
models, so they are reported in a separate, partial table.

| Dataset | Role | Domain | Frequency | Rows | Channels | Period | Original source |
|---|---|---|---|---:|---:|---|---|
| ETTh1, ETTh2 | core | electricity transformers: six load features and the oil temperature | hourly | 17,420 | 7 | 2016-07 to 2018-06 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) (Zhou et al., Informer, AAAI 2021) |
| ETTm1, ETTm2 | core | same transformers, finer sampling | 15 min | 69,680 | 7 | 2016-07 to 2018-06 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) |
| Weather | core | 21 meteorological indicators of one station in Jena, Germany | 10 min | 52,696 | 21 | 2020 | [Max Planck Institute for Biogeochemistry](https://www.bgc-jena.mpg.de/wetter/) |
| Exchange rate | core | daily exchange rates of eight countries | daily | 7,587 | 8 | 1990 to 2010 | [LSTNet data](https://github.com/laiguokun/multivariate-time-series-data) (Lai et al., SIGIR 2018) |
| Illness | core | weekly ratio of influenza-like illness patients in the United States | weekly | 966 | 7 | 2002 to 2020 | [CDC FluView / ILINet](https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html) |
| Electricity | supplementary | hourly consumption of 321 clients | hourly | 26,304 | 321 | 2016-07 to 2019-07 | [UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) |
| Traffic | supplementary | hourly occupancy of 862 freeway sensors in the San Francisco Bay Area | hourly | 17,544 | 862 | 2016-07 to 2018-07 | [Caltrans PeMS](https://pems.dot.ca.gov) |

**Protocol.**

- **Split before windowing.** Each series is split chronologically before any window is built, so no
  window crosses two partitions. The ETT datasets use the fixed split of the Informer paper, 12, 4 and
  4 months (8,640 / 2,880 / 2,880 hourly rows, 34,560 / 11,520 / 11,520 rows at 15 minutes). The
  others use 70 % / 10 % / 20 % of the rows for training, validation and test.
- **Scaling.** A per-channel standard scaler is fitted on the training partition only, and every
  metric (MAE, MSE, RMSE) is computed after inverting it, in the original units.
- **Windows.** Lookback of 96 steps, decoder overlap (`label_len`) of 48 for encoder-decoder models,
  stride 1. Horizons 96, 192, 336 and 720, except illness, whose short series use 24, 36, 48 and 60.
- **Calendar features** are built from the date column for the models that use them (Lag-Llama gets
  the six features it was pretrained with).
- **Seeds.** Trainable models run with seeds 42, 123 and 2026; the deterministic pretrained models
  run once.

## Short-horizon benchmark (M4)

The [M4 competition](https://github.com/Mcompetitions/M4-methods) dataset (Makridakis et al.,
International Journal of Forecasting, 2020): 100,000 univariate series in six frequency slices, with
the official train/test files, the official metadata (`M4-info.csv`) as the source of horizon and
seasonal period, and the official Naive2 forecasts (`submission-Naive2.csv`) as the reference of the
overall weighted average (OWA).

| Slice | Series | Horizon |
|---|---:|---:|
| Yearly | 23,000 | 6 |
| Quarterly | 24,000 | 8 |
| Monthly | 48,000 | 18 |
| Weekly | 359 | 13 |
| Daily | 4,227 | 14 |
| Hourly | 414 | 48 |

Each series is a sample. Its input is the last 96 values of its training history (zero-padded when
shorter), scaled with the mean and standard deviation of that history (set to 1 when the history is
constant). Trainable models are fitted with the last horizon of each training history as target, so
the official test values are used only to compute sMAPE, MASE and OWA, never in training.

## Pretraining overlap

A pretrained model is only zero-shot on a dataset it did not see during pretraining. Chronos-Bolt and
Chronos-2 saw in pretraining the training histories of four of the six M4 frequencies (not the test
values); TimesFM and Toto 2.0 did not see M4. The article lists, dataset by dataset, which benchmark
data each pretraining corpus contains.

## Agentic case study

The case study of the article gives an agent (Claude Sonnet 5.5, through the MCP server of this
library) a forecasting request on data that no model in the catalogue has seen. The four datasets are
outside the benchmark, and every forecast origin is later than the last update of the newest
pretrained weights in the library (TimesFM 3.0, 2026-09-02), so no pretrained model can have seen the
values it is tested on.

| Dataset | Source (terms) | Frequency | Columns | History used |
|---|---|---|---|---|
| German electricity | [Energy-Charts](https://www.energy-charts.info), Fraunhofer ISE (CC BY 4.0) | hourly (mean of 15-min values) | load, solar and onshore wind generation, in GW | 2025-07-01 to 2026-10-31 |
| Weather in Granada, Spain | [Open-Meteo](https://open-meteo.com) historical weather API, ERA5 (CC BY 4.0) | hourly | temperature, relative humidity, wind speed, surface pressure | 2025-07-01 to 2026-10-31 |
| Wikipedia page views | [Wikimedia pageviews API](https://wikimedia.org/api/rest_v1/) (CC0) | daily | user views of the English articles *Python (programming language)*, *Association football*, *Coffee*, *Moon* and *Climate change* | 2023-01-01 to 2026-10-31 |
| US river discharge | [USGS Water Services](https://waterservices.usgs.gov) (public domain) | daily | mean discharge (ft³/s) of the Potomac (site 01646500), the Mississippi at St. Louis (07010000) and the Columbia at The Dalles (14105700) | 2023-01-01 to 2026-10-31 |

Each dataset is forecast from three origins (hourly data: 2026-09-20, 2026-10-05 and 2026-10-20,
48 hours ahead; daily data: 2026-09-15, 2026-10-01 and 2026-10-17, 14 days ahead), which gives 12
cases. The agent and the baselines see only the rows before the origin; the following rows are kept
aside and read only to score the forecasts, as the MAE relative to that of the seasonal-naive
forecast (season 24 for hourly data, 7 for daily data).
