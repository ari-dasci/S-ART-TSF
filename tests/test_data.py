"""Comprehensive tests for the ``src.data`` utilities package."""

import pytest
import torch
import numpy as np
from typing import Dict


# =========================================================================== #
#                                METRICS                                       #
# =========================================================================== #
from s_transformers_lib.data.metrics import mse, mae, rmse, mape, smape, mase, compute_all_metrics


class TestMSE:
    def test_perfect_prediction(self):
        y = torch.randn(4, 24, 7)
        assert mse(y, y).item() == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self):
        pred = torch.tensor([1.0, 2.0, 3.0])
        target = torch.tensor([1.0, 2.0, 5.0])
        assert mse(pred, target).item() == pytest.approx(4.0 / 3.0, rel=1e-5)

    def test_output_is_scalar_tensor(self):
        result = mse(torch.randn(8, 10), torch.randn(8, 10))
        assert result.ndim == 0
        assert isinstance(result, torch.Tensor)


class TestMAE:
    def test_perfect_prediction(self):
        y = torch.randn(4, 24, 7)
        assert mae(y, y).item() == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self):
        pred = torch.tensor([1.0, 2.0, 3.0])
        target = torch.tensor([1.0, 2.0, 5.0])
        assert mae(pred, target).item() == pytest.approx(2.0 / 3.0, rel=1e-5)


class TestRMSE:
    def test_perfect_prediction(self):
        y = torch.randn(4, 24, 7)
        assert rmse(y, y).item() == pytest.approx(0.0, abs=1e-7)

    def test_sqrt_of_mse(self):
        p, t = torch.randn(8, 10), torch.randn(8, 10)
        assert rmse(p, t).item() == pytest.approx(mse(p, t).sqrt().item(), rel=1e-5)


class TestMAPE:
    def test_zero_target_stability(self):
        pred = torch.tensor([1.0])
        target = torch.tensor([0.0])
        result = mape(pred, target)
        assert torch.isfinite(result)

    def test_known_value(self):
        pred = torch.tensor([110.0])
        target = torch.tensor([100.0])
        assert mape(pred, target).item() == pytest.approx(10.0, rel=1e-2)


class TestSMAPE:
    def test_symmetry(self):
        a = torch.tensor([1.0, 2.0])
        b = torch.tensor([2.0, 1.0])
        assert smape(a, b).item() == pytest.approx(smape(b, a).item(), rel=1e-5)

    def test_perfect(self):
        y = torch.randn(10)
        assert smape(y, y).item() == pytest.approx(0.0, abs=1e-5)


class TestMASE:
    def test_naive_baseline(self):
        insample = torch.arange(10).float().unsqueeze(-1)  # (10, 1)
        pred = torch.tensor([[10.0], [11.0]])               # (2, 1)
        target = torch.tensor([[10.0], [11.0]])              # (2, 1)
        result = mase(pred, target, insample, freq=1)
        assert result.item() == pytest.approx(0.0, abs=1e-5)


class TestComputeAllMetrics:
    def test_returns_dict(self):
        p, t = torch.randn(4, 24, 7), torch.randn(4, 24, 7)
        result = compute_all_metrics(p, t)
        assert isinstance(result, dict)
        for key in ("mse", "mae", "rmse", "mape", "smape"):
            assert key in result
            assert isinstance(result[key], torch.Tensor)

    def test_mase_excluded(self):
        result = compute_all_metrics(torch.randn(4, 10), torch.randn(4, 10))
        assert "mase" not in result


# =========================================================================== #
#                                SCALERS                                       #
# =========================================================================== #
from s_transformers_lib.data.scalers import StandardScaler, MinMaxScaler, RobustScaler


class TestStandardScaler:
    def test_fit_transform_inverse(self):
        data = torch.randn(100, 7)
        sc = StandardScaler()
        sc.fit(data)
        scaled = sc.transform(data)
        recovered = sc.inverse_transform(scaled)
        assert torch.allclose(data, recovered, atol=1e-5)

    def test_numpy_input(self):
        data = np.random.randn(100, 7).astype(np.float32)
        sc = StandardScaler()
        sc.fit(data)
        scaled = sc.transform(data)
        assert isinstance(scaled, np.ndarray)
        recovered = sc.inverse_transform(scaled)
        np.testing.assert_allclose(data, recovered, atol=1e-4)

    def test_3d_input(self):
        data = torch.randn(8, 96, 7)
        sc = StandardScaler(dim=-1)
        sc.fit(data)
        scaled = sc.transform(data)
        recovered = sc.inverse_transform(scaled)
        assert torch.allclose(data, recovered, atol=1e-4)

    def test_not_fitted_raises(self):
        with pytest.raises(RuntimeError, match="not been fitted"):
            StandardScaler().transform(torch.randn(10, 3))

    def test_state_dict_roundtrip(self):
        data = torch.randn(50, 4)
        sc = StandardScaler()
        sc.fit(data)
        state = sc.state_dict()
        sc2 = StandardScaler()
        sc2.load_state_dict(state)
        assert torch.allclose(sc.transform(data), sc2.transform(data))

    def test_to_device(self):
        sc = StandardScaler()
        sc.fit(torch.randn(50, 3))
        sc.to("cpu")
        assert sc.mean_.device == torch.device("cpu")


class TestMinMaxScaler:
    def test_fit_transform_inverse(self):
        data = torch.randn(100, 5)
        sc = MinMaxScaler()
        sc.fit(data)
        scaled = sc.transform(data)
        recovered = sc.inverse_transform(scaled)
        assert torch.allclose(data, recovered, atol=1e-4)

    def test_range_01(self):
        data = torch.randn(200, 3)
        sc = MinMaxScaler(feature_range=(0.0, 1.0))
        sc.fit(data)
        scaled = sc.transform(data)
        # Tensor returned (not numpy)
        assert scaled.min() >= -0.01
        assert scaled.max() <= 1.01

    def test_custom_range(self):
        data = torch.randn(200, 3)
        sc = MinMaxScaler(feature_range=(-1.0, 1.0))
        sc.fit(data)
        scaled = sc.transform(data)
        assert scaled.min() >= -1.01
        assert scaled.max() <= 1.01

    def test_numpy_roundtrip(self):
        data = np.random.randn(80, 4).astype(np.float32)
        sc = MinMaxScaler()
        sc.fit(data)
        recovered = sc.inverse_transform(sc.transform(data))
        np.testing.assert_allclose(data, recovered, atol=1e-4)


class TestRobustScaler:
    def test_fit_transform_inverse(self):
        data = torch.randn(200, 6)
        sc = RobustScaler()
        sc.fit(data)
        scaled = sc.transform(data)
        recovered = sc.inverse_transform(scaled)
        assert torch.allclose(data, recovered, atol=1e-4)

    def test_outlier_robustness(self):
        data = torch.randn(200, 3)
        data[0, 0] = 1000.0  # outlier
        sc = RobustScaler()
        sc.fit(data)
        scaled = sc.transform(data)
        # Median-based: most values should be moderate
        assert scaled[1:].abs().mean() < 5.0

    def test_numpy_roundtrip(self):
        data = np.random.randn(100, 4).astype(np.float32)
        sc = RobustScaler()
        sc.fit(data)
        recovered = sc.inverse_transform(sc.transform(data))
        np.testing.assert_allclose(data, recovered, atol=1e-4)


# =========================================================================== #
#                                 REVIN                                        #
# =========================================================================== #
from s_transformers_lib.data.revin import RevIN


class TestRevIN:
    def test_norm_denorm_roundtrip(self):
        revin = RevIN(num_features=7, affine=False)
        x = torch.randn(4, 96, 7)
        x_norm = revin(x, mode="norm")
        x_back = revin(x_norm, mode="denorm")
        assert torch.allclose(x, x_back, atol=1e-5)

    def test_norm_denorm_with_affine(self):
        revin = RevIN(num_features=7, affine=True)
        x = torch.randn(4, 96, 7)
        x_norm = revin(x, mode="norm")
        x_back = revin(x_norm, mode="denorm")
        assert torch.allclose(x, x_back, atol=1e-4)

    def test_subtract_last(self):
        revin = RevIN(num_features=5, affine=False, subtract_last=True)
        x = torch.randn(2, 50, 5)
        x_norm = revin(x, mode="norm")
        x_back = revin(x_norm, mode="denorm")
        assert torch.allclose(x, x_back, atol=1e-5)

    def test_output_shape(self):
        revin = RevIN(num_features=3)
        x = torch.randn(8, 32, 3)
        out = revin(x, mode="norm")
        assert out.shape == x.shape

    def test_invalid_mode_raises(self):
        revin = RevIN(num_features=3)
        with pytest.raises(ValueError, match="Invalid mode"):
            revin(torch.randn(2, 10, 3), mode="bad")

    def test_affine_parameters_exist(self):
        revin = RevIN(num_features=5, affine=True)
        assert hasattr(revin, "affine_weight")
        assert hasattr(revin, "affine_bias")
        assert revin.affine_weight.shape == (5,)

    def test_no_affine_parameters(self):
        revin = RevIN(num_features=5, affine=False)
        assert not hasattr(revin, "affine_weight")

    def test_gradient_flows(self):
        revin = RevIN(num_features=3, affine=True)
        x = torch.randn(2, 10, 3, requires_grad=True)
        out = revin(x, mode="norm")
        out.sum().backward()
        assert x.grad is not None
        assert revin.affine_weight.grad is not None


# =========================================================================== #
#                            TIME FEATURES                                     #
# =========================================================================== #
from s_transformers_lib.data.time_features import (
    FREQ_MAP, extract_time_features, cyclical_encode, Time2Vec,
)


class TestFreqMap:
    def test_keys(self):
        for k in ("s", "t", "h", "d", "b", "w", "m", "a"):
            assert k in FREQ_MAP

    def test_hourly_features(self):
        assert FREQ_MAP["h"] == 4


class TestExtractTimeFeatures:
    def test_hourly(self):
        import pandas as pd
        dates = pd.date_range("2020-01-01", periods=100, freq="h")
        feats = extract_time_features(dates, freq="h")
        assert feats.shape == (100, 4)
        assert feats.dtype == np.float32

    def test_daily(self):
        import pandas as pd
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        feats = extract_time_features(dates, freq="d")
        assert feats.shape == (30, 3)

    def test_minutely(self):
        import pandas as pd
        dates = pd.date_range("2020-01-01", periods=60, freq="min")
        feats = extract_time_features(dates, freq="t")
        assert feats.shape == (60, 5)

    def test_values_in_range(self):
        import pandas as pd
        dates = pd.date_range("2020-01-01", periods=500, freq="h")
        feats = extract_time_features(dates, freq="h")
        assert feats.min() >= -0.6
        assert feats.max() <= 0.6


class TestCyclicalEncode:
    def test_numpy(self):
        hours = np.arange(24)
        s, c = cyclical_encode(hours, period=24.0)
        assert s.shape == (24,)
        assert c.shape == (24,)
        # sin(0) ≈ 0
        assert abs(s[0]) < 1e-5

    def test_torch(self):
        hours = torch.arange(24)
        s, c = cyclical_encode(hours, period=24.0)
        assert isinstance(s, torch.Tensor)
        assert s.shape == (24,)

    def test_period_consistency(self):
        v = np.array([0, 12])
        s, c = cyclical_encode(v, period=24.0)
        # 0 and 12 are half-period apart → sin should be ~equal magnitude, opposite sign
        assert abs(s[0] + s[1]) < 0.1  # sin(0)+sin(pi)≈0


class TestTime2Vec:
    def test_output_shape(self):
        t2v = Time2Vec(in_features=4, d_model=32)
        t = torch.randn(8, 96, 4)
        out = t2v(t)
        assert out.shape == (8, 96, 32)

    def test_2d_input(self):
        t2v = Time2Vec(in_features=1, d_model=16)
        t = torch.randn(4, 50)
        out = t2v(t)
        assert out.shape == (4, 50, 16)

    def test_d_model_1(self):
        t2v = Time2Vec(in_features=1, d_model=1)
        t = torch.randn(2, 10, 1)
        out = t2v(t)
        assert out.shape == (2, 10, 1)

    def test_gradient_flows(self):
        t2v = Time2Vec(in_features=2, d_model=8)
        t = torch.randn(2, 10, 2, requires_grad=True)
        out = t2v(t)
        out.sum().backward()
        assert t.grad is not None


# =========================================================================== #
#                               MASKING                                        #
# =========================================================================== #
from s_transformers_lib.data.masking import (
    create_padding_mask, create_nan_mask, combine_masks, to_attention_mask,
)


class TestCreatePaddingMask:
    def test_shape(self):
        lengths = torch.tensor([3, 5, 2])
        mask = create_padding_mask(lengths, max_len=6)
        assert mask.shape == (3, 6)

    def test_values(self):
        lengths = torch.tensor([3])
        mask = create_padding_mask(lengths, max_len=5)
        assert mask[0].tolist() == [False, False, False, True, True]

    def test_full_length(self):
        lengths = torch.tensor([5])
        mask = create_padding_mask(lengths, max_len=5)
        assert not mask.any()


class TestCreateNanMask:
    def test_detects_nans(self):
        x = torch.tensor([1.0, float("nan"), 3.0])
        mask = create_nan_mask(x)
        assert mask.tolist() == [False, True, False]

    def test_3d(self):
        x = torch.randn(2, 10, 3)
        x[0, 5, 1] = float("nan")
        mask = create_nan_mask(x)
        assert mask.shape == x.shape
        assert mask[0, 5, 1].item() is True
        assert mask.sum().item() == 1


class TestCombineMasks:
    def test_or_logic(self):
        a = torch.tensor([True, False, False])
        b = torch.tensor([False, True, False])
        result = combine_masks(a, b)
        assert result.tolist() == [True, True, False]

    def test_three_masks(self):
        a = torch.tensor([True, False, False])
        b = torch.tensor([False, True, False])
        c = torch.tensor([False, False, True])
        result = combine_masks(a, b, c)
        assert result.tolist() == [True, True, True]


class TestToAttentionMask:
    def test_shape_no_query_len(self):
        kpm = torch.tensor([[False, False, True]])
        mask = to_attention_mask(kpm)
        assert mask.shape == (1, 1, 1, 3)

    def test_shape_with_query_len(self):
        kpm = torch.tensor([[False, True, False]])
        mask = to_attention_mask(kpm, n_heads=4, query_len=10)
        assert mask.shape == (1, 4, 10, 3)

    def test_inf_at_masked(self):
        kpm = torch.tensor([[False, True]])
        mask = to_attention_mask(kpm)
        assert mask[0, 0, 0, 0].item() == 0.0
        assert mask[0, 0, 0, 1].item() == float("-inf")


# =========================================================================== #
#                              IMPUTATION                                      #
# =========================================================================== #
from s_transformers_lib.data.imputation import zero_fill, mean_fill, forward_fill, linear_interpolate


class TestZeroFill:
    def test_fills_with_zero(self):
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        mask = torch.tensor([[[False, True], [True, False]]])
        result = zero_fill(x, mask)
        assert result[0, 0, 1].item() == 0.0
        assert result[0, 1, 0].item() == 0.0
        assert result[0, 0, 0].item() == 1.0

    def test_no_mask(self):
        x = torch.randn(2, 10, 3)
        mask = torch.zeros_like(x, dtype=torch.bool)
        assert torch.allclose(zero_fill(x, mask), x)


class TestMeanFill:
    def test_fills_with_channel_mean(self):
        x = torch.tensor([[[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]]])
        mask = torch.tensor([[[False, False], [True, False], [False, True]]])
        result = mean_fill(x, mask)
        # Channel 0 valid values: 1, 5 → mean = 3
        assert result[0, 1, 0].item() == pytest.approx(3.0, rel=1e-5)
        # Channel 1 valid values: 10, 20 → mean = 15
        assert result[0, 2, 1].item() == pytest.approx(15.0, rel=1e-5)


class TestForwardFill:
    def test_basic(self):
        x = torch.tensor([[[1.0], [0.0], [3.0]]])
        mask = torch.tensor([[[False], [True], [False]]])
        result = forward_fill(x, mask)
        assert result[0, 1, 0].item() == 1.0  # filled from t=0

    def test_leading_missing_untouched(self):
        x = torch.tensor([[[0.0], [5.0], [0.0]]])
        mask = torch.tensor([[[True], [False], [True]]])
        result = forward_fill(x, mask)
        # Leading missing stays as-is
        assert result[0, 0, 0].item() == 0.0
        # Trailing gets forward-filled from t=1
        assert result[0, 2, 0].item() == 5.0


class TestLinearInterpolate:
    def test_simple_gap(self):
        x = torch.tensor([[[0.0], [999.0], [2.0]]])
        mask = torch.tensor([[[False], [True], [False]]])
        result = linear_interpolate(x, mask)
        assert result[0, 1, 0].item() == pytest.approx(1.0, abs=0.1)

    def test_no_missing(self):
        x = torch.randn(2, 10, 3)
        mask = torch.zeros(2, 10, 3, dtype=torch.bool)
        result = linear_interpolate(x, mask)
        assert torch.allclose(result, x)

    def test_shape_preserved(self):
        x = torch.randn(4, 20, 5)
        mask = torch.zeros(4, 20, 5, dtype=torch.bool)
        mask[:, 5:8, :] = True
        result = linear_interpolate(x, mask)
        assert result.shape == x.shape


# =========================================================================== #
#                              DATASETS                                        #
# =========================================================================== #
from s_transformers_lib.data.datasets import TimeSeriesDataset, create_dataloaders


class TestTimeSeriesDataset:
    def test_length(self):
        data = torch.randn(200, 7)
        ds = TimeSeriesDataset(data, seq_len=96, pred_len=24, stride=1)
        # windows: 0..119, 1..120, ..., 80..199 → 200-120+1=81
        assert len(ds) == 200 - 96 - 24 + 1

    def test_encoder_only_keys(self):
        data = torch.randn(200, 5)
        ds = TimeSeriesDataset(data, seq_len=50, pred_len=10, mode="encoder_only")
        sample = ds[0]
        assert "x" in sample
        assert "y" in sample
        assert sample["x"].shape == (50, 5)
        assert sample["y"].shape == (10, 5)

    def test_encoder_decoder_keys(self):
        data = torch.randn(200, 5)
        ds = TimeSeriesDataset(
            data, seq_len=50, pred_len=10, label_len=20, mode="encoder_decoder"
        )
        sample = ds[0]
        assert "x" in sample
        assert "y" in sample
        assert "y_full" in sample
        assert sample["x"].shape == (50, 5)
        assert sample["y"].shape == (10, 5)
        assert sample["y_full"].shape == (30, 5)  # label_len + pred_len

    def test_with_time_stamps(self):
        data = torch.randn(200, 5)
        stamps = torch.randn(200, 4)
        ds = TimeSeriesDataset(
            data, seq_len=50, pred_len=10, time_stamps=stamps, mode="encoder_only"
        )
        sample = ds[0]
        assert "x_mark" in sample
        assert sample["x_mark"].shape == (50, 4)

    def test_stride(self):
        data = torch.randn(200, 3)
        ds1 = TimeSeriesDataset(data, seq_len=50, pred_len=10, stride=1)
        ds2 = TimeSeriesDataset(data, seq_len=50, pred_len=10, stride=5)
        assert len(ds2) < len(ds1)

    def test_numpy_input(self):
        data = np.random.randn(100, 4).astype(np.float32)
        ds = TimeSeriesDataset(data, seq_len=30, pred_len=10)
        sample = ds[0]
        assert isinstance(sample["x"], torch.Tensor)

    def test_dataloader_iteration(self):
        data = torch.randn(200, 5)
        ds = TimeSeriesDataset(data, seq_len=50, pred_len=10)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        batch = next(iter(loader))
        assert batch["x"].shape == (8, 50, 5)
        assert batch["y"].shape == (8, 10, 5)


class TestCreateDataloaders:
    def test_returns_three_loaders(self):
        data = torch.randn(500, 5)
        train_dl, val_dl, test_dl = create_dataloaders(
            data, seq_len=50, pred_len=10, batch_size=16
        )
        assert len(train_dl) > 0
        assert len(val_dl) > 0
        assert len(test_dl) > 0

    def test_temporal_split_no_leak(self):
        data = torch.arange(100).float().unsqueeze(-1)  # (100, 1)
        train_dl, val_dl, test_dl = create_dataloaders(
            data, seq_len=10, pred_len=5, train_ratio=0.6, val_ratio=0.2,
            batch_size=128, shuffle_train=False,
        )
        train_max = max(b["y"].max().item() for b in train_dl)
        val_min = min(b["x"].min().item() for b in val_dl)
        # Train data is strictly before val data in terms of raw indices
        assert train_max <= val_min + 20  # allows overlap within windows

    def test_with_time_stamps(self):
        data = torch.randn(300, 5)
        stamps = torch.randn(300, 4)
        train_dl, _, _ = create_dataloaders(
            data, seq_len=30, pred_len=10, time_stamps=stamps, batch_size=8
        )
        batch = next(iter(train_dl))
        assert "x_mark" in batch

    def test_encoder_decoder_mode(self):
        data = torch.randn(300, 5)
        train_dl, _, _ = create_dataloaders(
            data, seq_len=50, pred_len=10, label_len=20,
            mode="encoder_decoder", batch_size=8
        )
        batch = next(iter(train_dl))
        assert "y_full" in batch
        assert batch["y_full"].shape[1] == 30  # label_len + pred_len


# =========================================================================== #
#                       PACKAGE-LEVEL IMPORTS                                  #
# =========================================================================== #


class TestPackageImports:
    """Verify that all public symbols are accessible from ``src.data``."""

    def test_metrics(self):
        from s_transformers_lib.data import mse, mae, rmse, mape, smape, mase, compute_all_metrics
        assert callable(mse)

    def test_scalers(self):
        from s_transformers_lib.data import StandardScaler, MinMaxScaler, RobustScaler
        assert StandardScaler is not None

    def test_revin(self):
        from s_transformers_lib.data import RevIN
        assert RevIN is not None

    def test_time_features(self):
        from s_transformers_lib.data import FREQ_MAP, extract_time_features, cyclical_encode, Time2Vec
        assert isinstance(FREQ_MAP, dict)

    def test_masking(self):
        from s_transformers_lib.data import create_padding_mask, create_nan_mask, combine_masks, to_attention_mask
        assert callable(create_padding_mask)

    def test_imputation(self):
        from s_transformers_lib.data import zero_fill, mean_fill, forward_fill, linear_interpolate
        assert callable(zero_fill)

    def test_datasets(self):
        from s_transformers_lib.data import TimeSeriesDataset, create_dataloaders
        assert callable(create_dataloaders)
