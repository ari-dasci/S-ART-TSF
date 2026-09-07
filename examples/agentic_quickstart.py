"""Agentic quickstart — how a third party (human or agent) uses the library.

Everything an agent needs is on the top-level namespace and reads as one flow:
discover -> recommend -> describe -> forecast. Run:

    python examples/agentic_quickstart.py
"""

import torch

import s_transformers_lib as st

# 1) DISCOVER — what models exist, and which are regular-multivariate & non-irregular.
print("total models:", len(st.list_models()))
regular = st.filter_models(
    lambda c: c.supports_regular_mts and not c.requires_irregular_times
)
print("regular multivariate candidates:", len(regular))

# 2) RECOMMEND — best models for a concrete task (optionally biased by a leaderboard).
task = st.TaskDescriptor(horizon=24, multivariate=True, exogenous=False, irregular=False)
recs = st.recommend_models(task, ranks={"patchtst": 1.0, "itransformer": 2.0}, top_k=3)
print("recommended:", [r["name"] for r in recs])

chosen = recs[0]["name"]

# 3) DESCRIBE — read the model card: family, capabilities, and the config schema
#    that tells you exactly which fields to set.
card = st.describe_model(chosen)
print(f"\n{chosen}: family={card.family}")
print("  summary:", card.summary or "(none)")
print("  requires_time_marks:", card.capabilities.requires_time_marks)
print("  config fields:", list(card.config_schema.get("properties", {}))[:6], "...")

# 4) FORECAST — build the config from the schema's fields, create, predict.
Cfg = st.get_config_class(chosen)
model = st.create_model(chosen, config=Cfg(seq_len=96, pred_len=task.horizon, enc_in=7, c_out=7))
model.eval()
x = torch.randn(4, 96, 7)  # (batch, seq_len, channels)
with torch.no_grad():
    out = model.predict(st.ForecastInput(x=x))
print(f"\nforecast with {chosen}: {tuple(out.prediction.shape)} (batch, pred_len, channels)")
print("done — discovery to forecast in a handful of calls.")
