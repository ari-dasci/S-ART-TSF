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
from s_transformers_lib.model_cards import benchmark_ranks, load_benchmark_evidence
from s_transformers_lib import model_cards, selection
from s_transformers_lib.selection import benchmark_scenario, infeasibility_reason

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

    def test_plain_task_offers_every_model(self):
        """A multivariate task without covariates can be run by every model."""
        names = [c["name"] for c in recommend_models(TaskDescriptor(horizon=8), top_k=50)]
        assert sorted(names) == sorted(list_models())

    def test_zero_shot_only(self):
        """zero_shot_only keeps exactly the pretrained wrappers."""
        recs = recommend_models(TaskDescriptor(horizon=8, zero_shot_only=True), top_k=50)
        assert {c["name"] for c in recs} == PRETRAINED
        assert all(not c["needs_training"] for c in recs)

    def test_exogenous_task(self):
        """Exogenous tasks keep only the models that use covariates."""
        names = [c["name"] for c in recommend_models(TaskDescriptor(horizon=8, exogenous=True), top_k=50)]
        assert names == ["timexer"]

    def test_without_ranking_order_is_pretrained_first_and_says_so(self):
        """With scenario=None, pretrained models come first and `why` admits it is not an accuracy ranking."""
        recs = recommend_models(TaskDescriptor(horizon=8), scenario=None, top_k=7)
        assert {c["name"] for c in recs[:5]} == PRETRAINED
        assert all("not an accuracy ranking" in c["why"] for c in recs)

    def test_default_order_follows_the_shipped_benchmark(self):
        """By default the order is the benchmark ranking of the scenario the horizon falls in."""
        for horizon, scenario in [(14, "short_horizon"), (96, "long_horizon")]:
            assert benchmark_scenario(TaskDescriptor(horizon=horizon)) == scenario
            ranks = benchmark_ranks(scenario)
            recs = recommend_models(TaskDescriptor(horizon=horizon), top_k=50)
            ranked = [c["name"] for c in recs if c["name"] in ranks]
            assert ranked == sorted(ranked, key=lambda n: (ranks[n], n))
            assert all(f"{scenario.replace('_', '-')} benchmark" in c["why"] for c in recs if c["name"] in ranks)
            assert all(c["benchmark"][scenario]["mean_rank"] == ranks[c["name"]] for c in recs if c["name"] in ranks)

    def test_unknown_scenario_is_rejected(self):
        """Only the two benchmark scenarios, 'auto' and None are accepted."""
        with pytest.raises(ValueError, match="scenario"):
            recommend_models(TaskDescriptor(horizon=8), scenario="medium")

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
        tasks = [TaskDescriptor(horizon=8), TaskDescriptor(horizon=8, exogenous=True),
                 TaskDescriptor(horizon=8, univariate=True)]
        for name, caps in load_capabilities().items():
            assert any(infeasibility_reason(caps, t) is None for t in tasks), name


class TestBenchmarkEvidence:
    """The benchmark evidence shipped with the library."""

    def test_every_ranked_model_is_registered(self):
        """The evidence only names registered models (a new model may not be ranked yet)."""
        ranked = set(load_benchmark_evidence()["models"])
        assert ranked and ranked <= set(list_models()), sorted(ranked - set(list_models()))

    def test_unranked_models_go_last(self, monkeypatch):
        """A feasible model the benchmark did not rank (here CATS, removed) is listed last."""
        full = load_benchmark_evidence()
        partial = dict(full, models={m: e for m, e in full["models"].items() if m != "cats"})
        monkeypatch.setattr(selection, "load_benchmark_evidence", lambda: partial)
        monkeypatch.setattr(selection, "benchmark_ranks", lambda scenario: {
            m: e[scenario]["mean_rank"] for m, e in partial["models"].items() if scenario in e})
        monkeypatch.setattr(model_cards, "load_benchmark_evidence", lambda: partial)
        recs = recommend_models(TaskDescriptor(horizon=96), top_k=50)
        assert recs[-1]["name"] == "cats" and recs[-1]["benchmark"] == {} and "not ranked" in recs[-1]["why"]
        assert describe_model("cats", with_config_schema=False).runtime == {}
        ranked = {"cats": 1.0, "patchtst": 2.0}
        names = [c["name"] for c in recommend_models(TaskDescriptor(horizon=96), ranks=ranked, top_k=50)]
        assert names[:2] == ["cats", "patchtst"] and len(names) > 2

    def test_records_are_consistent(self):
        """Positions follow the mean ranks, and the scenario's tied list matches the records."""
        evidence = load_benchmark_evidence()
        for scenario, summary in evidence["scenarios"].items():
            entries = {m: e[scenario] for m, e in evidence["models"].items() if scenario in e}
            assert len(entries) == summary["n_models"]
            assert sorted(m for m, e in entries.items() if e["tied_with_best"]) == summary["tied_with_best"]
            assert entries[summary["best"]]["position"] == 1
            for e in entries.values():
                better = sum(other["mean_rank"] < e["mean_rank"] for other in entries.values())
                assert e["position"] == better + 1

    def test_card_carries_the_evidence_with_its_source(self):
        """A model card's runtime section is the benchmark record plus its provenance."""
        card = describe_model("chronos_bolt", with_config_schema=False)
        assert card.runtime["short_horizon"]["position"] >= 1
        assert "protocol" in card.runtime["source"]
