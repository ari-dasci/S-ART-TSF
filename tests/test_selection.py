"""Tests for model selection (s_transformers_lib.selection) and name resolution."""

import pytest

from s_transformers_lib import (
    TaskDescriptor,
    capabilities,
    describe_model,
    list_models,
    recommend_models,
    resolve_model_name,
)
from s_transformers_lib.interfaces.capabilities import load_capabilities
from s_transformers_lib.selection import infeasibility_reason

PRETRAINED = {"chronos2", "chronos_bolt", "lag_llama", "timesfm", "toto2"}


class TestResolveModelName:
    """Canonical names, aliases, spelling variants and suggestions."""

    @pytest.mark.parametrize(
        "given, expected",
        [
            ("patchtst", "patchtst"),
            ("PatchTST", "patchtst"),
            ("Chronos-Bolt", "chronos_bolt"),
            ("lag_llama_pretrained", "lag_llama"),
            ("chronos2-pretrained", "chronos2"),
            (" contiformer-fast ", "contiformer_fast"),
            ("ContiFormer", "contiformer_fast"),  # the published one is not exposed
        ],
    )
    def test_resolves_aliases(self, given, expected):
        """Every alias and spelling variant maps to the canonical key."""
        assert resolve_model_name(given) == expected

    def test_unknown_name_raises_with_suggestion(self):
        """A typo raises KeyError that names the closest model."""
        with pytest.raises(KeyError, match="Did you mean: patchtst"):
            resolve_model_name("patchtsst")

    def test_capabilities_and_cards_accept_aliases(self):
        """capabilities() and describe_model() resolve aliases to the canonical card."""
        assert capabilities("Chronos-Bolt") == capabilities("chronos_bolt")
        assert describe_model("lag_llama_pretrained", with_config_schema=False).name == "lag_llama"


class TestTaskDescriptor:
    """Validation and derived properties."""

    def test_invalid_horizon_raises(self):
        """Horizon and channel counts must be positive."""
        with pytest.raises(ValueError):
            TaskDescriptor(horizon=0)
        with pytest.raises(ValueError):
            TaskDescriptor(horizon=4, n_channels=0)

    def test_one_channel_means_univariate(self):
        """n_channels=1 makes the task univariate even if multivariate=True."""
        task = TaskDescriptor(horizon=4, n_channels=1)
        assert task.is_univariate and not task.is_multivariate


class TestRecommendModels:
    """Feasibility, ordering and honesty of the reasons."""

    def test_irregular_task_returns_irregular_models(self):
        """Irregular tasks get the irregular-only models (this used to return [])."""
        names = [c["name"] for c in recommend_models(TaskDescriptor(horizon=8, irregular=True), top_k=50)]
        assert names == ["tpatchgnn"]

    def test_regular_task_excludes_irregular_only_models(self):
        """tpatchgnn is never offered for regular data."""
        names = [c["name"] for c in recommend_models(TaskDescriptor(horizon=8), top_k=50)]
        assert "tpatchgnn" not in names and len(names) == len(list_models()) - 1

    def test_zero_shot_only(self):
        """zero_shot_only keeps exactly the pretrained wrappers."""
        recs = recommend_models(TaskDescriptor(horizon=8, zero_shot_only=True), top_k=50)
        assert {c["name"] for c in recs} == PRETRAINED
        assert all(not c["needs_training"] for c in recs)

    def test_exogenous_task(self):
        """Exogenous tasks keep only the models that use covariates."""
        names = [c["name"] for c in recommend_models(TaskDescriptor(horizon=8, exogenous=True), top_k=50)]
        assert names == ["timexer"]

    def test_default_order_is_pretrained_first_and_says_so(self):
        """Without ranks, pretrained models come first and `why` admits it is not an accuracy ranking."""
        recs = recommend_models(TaskDescriptor(horizon=8), top_k=7)
        assert {c["name"] for c in recs[:5]} == PRETRAINED
        assert all("not an accuracy ranking" in c["why"] for c in recs)

    def test_ranks_order_candidates(self):
        """Provided ranks decide the order; unranked models go last."""
        recs = recommend_models(TaskDescriptor(horizon=8), ranks={"itransformer": 1.0, "patchtst": 2.0}, top_k=3)
        assert [c["name"] for c in recs[:2]] == ["itransformer", "patchtst"]
        assert "mean rank 1.00" in recs[0]["why"]

    def test_long_horizon_note_for_chronos_bolt(self):
        """Horizons beyond Chronos-Bolt's native 64 steps carry a note."""
        recs = recommend_models(TaskDescriptor(horizon=96, zero_shot_only=True), top_k=50)
        bolt = next(c for c in recs if c["name"] == "chronos_bolt")
        assert any("native 64" in n for n in bolt["notes"])

    def test_every_model_is_feasible_for_some_task(self):
        """No declared model is unreachable by every task."""
        tasks = [TaskDescriptor(horizon=8), TaskDescriptor(horizon=8, irregular=True),
                 TaskDescriptor(horizon=8, exogenous=True), TaskDescriptor(horizon=8, univariate=True)]
        for name, caps in load_capabilities().items():
            assert any(infeasibility_reason(caps, t) is None for t in tasks), name
