"""Tests for runtime availability checks (s_transformers_lib.availability).

A fake HuggingFace cache and monkeypatched package lookups make the results
independent of what is installed or downloaded on the test machine.
"""

import pytest

from s_transformers_lib import check_availability
from s_transformers_lib import availability as av


@pytest.fixture
def fake_cache(tmp_path):
    """An empty HuggingFace hub cache directory."""
    return tmp_path / "hub"


def _add_snapshot(cache, repo_id):
    """Create a non-empty snapshot of ``repo_id`` in ``cache``."""
    snap = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")


def test_trained_models_need_training(fake_cache):
    """A from-scratch model is never 'ready' for zero-shot forecasting."""
    result = check_availability("patchtst", cache_dir=fake_cache)
    assert result.needs_training and not result.can_forecast_zero_shot
    assert "fit()" in result.reasons[0]


def test_cached_weights_and_packages_make_a_model_available(fake_cache, monkeypatch):
    """Package found + weights cached -> available, even offline."""
    _add_snapshot(fake_cache, "amazon/chronos-bolt-small")
    monkeypatch.setattr(av, "_module_installed", lambda name: True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    result = check_availability("Chronos-Bolt", cache_dir=fake_cache)
    assert result.model == "chronos_bolt"
    assert result.can_forecast_zero_shot and result.weights == {"amazon/chronos-bolt-small": "cached"}


def test_missing_weights_offline_is_an_error(fake_cache, monkeypatch):
    """Weights not cached + HF_HUB_OFFLINE -> unavailable, with the reason."""
    monkeypatch.setattr(av, "_module_installed", lambda name: True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    result = check_availability("chronos2", cache_dir=fake_cache)
    assert not result.can_forecast_zero_shot
    assert result.weights == {"amazon/chronos-2": "unavailable_offline"}
    assert "HF_HUB_OFFLINE" in result.reasons[0]


def test_missing_weights_online_will_download(fake_cache, monkeypatch):
    """Weights not cached but downloads allowed -> available, marked will_download."""
    monkeypatch.setattr(av, "_module_installed", lambda name: True)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    result = check_availability("chronos2", cache_dir=fake_cache)
    assert result.can_forecast_zero_shot and result.weights["amazon/chronos-2"] == "will_download"


def test_missing_package_gives_install_command(fake_cache, monkeypatch):
    """A missing package is reported with its pip command."""
    _add_snapshot(fake_cache, "amazon/chronos-bolt-small")
    monkeypatch.setattr(av, "_module_installed", lambda name: False)
    result = check_availability("chronos_bolt", cache_dir=fake_cache)
    assert not result.can_forecast_zero_shot
    assert result.missing_packages == ["chronos"] and "chronos-forecasting" in result.install


def test_python_version_requirement(fake_cache, monkeypatch):
    """toto2 needs Python >= 3.12; older interpreters are reported."""
    monkeypatch.setattr(av, "_module_installed", lambda name: True)
    monkeypatch.setattr(av, "_python_satisfies", lambda minimum: False)
    _add_snapshot(fake_cache, "Datadog/Toto-2.0-22m")
    result = check_availability("toto2", cache_dir=fake_cache)
    assert not result.python_ok and not result.can_forecast_zero_shot


def test_unknown_model_raises_with_suggestion():
    """Unknown names raise KeyError with a suggestion."""
    with pytest.raises(KeyError, match="chronos_bolt"):
        check_availability("chronos_bollt")


def test_empty_snapshot_is_not_cached(fake_cache):
    """An empty snapshot directory does not count as downloaded weights."""
    (fake_cache / "models--amazon--chronos-2" / "snapshots" / "empty").mkdir(parents=True)
    assert not av.weights_cached("amazon/chronos-2", fake_cache)


def test_known_issue_blocks_the_model(fake_cache, monkeypatch):
    """A documented known issue makes an otherwise runnable model not ready."""
    from s_transformers_lib import model_cards

    docs = dict(model_cards.load_model_docs())
    docs["chronos_bolt"] = {**docs["chronos_bolt"], "known_issue": "broken for testing"}
    monkeypatch.setattr(av, "load_model_docs", lambda: docs)
    monkeypatch.setattr(av, "_module_installed", lambda name: True)
    _add_snapshot(fake_cache, "amazon/chronos-bolt-small")
    result = check_availability("chronos_bolt", cache_dir=fake_cache)
    assert not result.can_forecast_zero_shot and "known issue: broken for testing" in result.reasons
