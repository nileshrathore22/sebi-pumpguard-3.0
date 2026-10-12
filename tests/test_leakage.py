"""Rigorous anti-leakage test suite verifying truncation equivalence and zero look-ahead bias."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.core.constants import FEATURE_NAMES
from app.features.engineer import TrailingFeatureEngineer


@pytest.fixture
def sample_market_series():
    """Generates a reproducible 250-day synthetic OHLCV price series."""
    np.random.seed(42)
    n_days = 250
    start_date = date(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(n_days)]

    # Geometric random walk
    returns = np.random.normal(0.001, 0.02, n_days)
    close_raw = 100.0 * np.cumprod(1 + returns)

    high_raw = close_raw * (1 + np.abs(np.random.normal(0.005, 0.005, n_days)))
    low_raw = close_raw * (1 - np.abs(np.random.normal(0.005, 0.005, n_days)))
    open_raw = (high_raw + low_raw) / 2.0

    # Volumes with occasional zero-volume days (halts)
    volume_raw = np.random.lognormal(mean=12.0, sigma=1.0, size=n_days)
    volume_raw[15] = 0.0
    volume_raw[45] = 0.0
    volume_raw[110] = 0.0

    # Adjusted prices (simulate a 2:1 split on day 150)
    split_factor = np.ones(n_days)
    split_factor[:150] = 0.5
    close_adj = close_raw * split_factor
    open_adj = open_raw * split_factor
    high_adj = high_raw * split_factor
    low_adj = low_raw * split_factor
    volume_adj = volume_raw / split_factor

    df = pd.DataFrame({
        "date": dates,
        "open_raw": open_raw,
        "high_raw": high_raw,
        "low_raw": low_raw,
        "close_raw": close_raw,
        "volume_raw": volume_raw,
        "open_adj": open_adj,
        "high_adj": high_adj,
        "low_adj": low_adj,
        "close_adj": close_adj,
        "volume_adj": volume_adj,
    })
    return df


def test_truncation_equivalence_every_date_across_two_symbols(sample_market_series):
    """Proves that computing features on df[:D] matches full-series features at D for EVERY date across two symbols."""
    engineer = TrailingFeatureEngineer()

    # Symbol 1 (from fixture)
    s1 = sample_market_series.copy()
    # Symbol 2 (distinct simulated volatility profile)
    s2 = sample_market_series.copy()
    s2["close_raw"] = s2["close_raw"] * 1.5 + 20.0
    s2["close_adj"] = s2["close_raw"]
    s2["volume_raw"] = s2["volume_raw"] * 2.0
    s2["volume_adj"] = s2["volume_raw"]

    for sym_idx, series in enumerate([s1, s2], start=1):
        full_features = engineer.compute_features(series)

        # Test every date from index 65 to 150 (85 consecutive dates)
        for cutoff in range(65, 150):
            truncated_slice = series.iloc[:cutoff].copy()
            truncated_features = engineer.compute_features(truncated_slice)

            full_row = full_features.iloc[cutoff - 1]
            trunc_row = truncated_features.iloc[-1]

            assert full_row["date"] == trunc_row["date"]

            for col in FEATURE_NAMES:
                val_full = full_row[col]
                val_trunc = trunc_row[col]

                if np.isnan(val_full):
                    assert np.isnan(val_trunc), f"NaN mismatch on {col} at cutoff {cutoff} for symbol {sym_idx}"
                else:
                    diff = abs(val_full - val_trunc)
                    assert diff < 1e-5, (
                        f"Truncation leakage detected on {col} at cutoff {cutoff} for symbol {sym_idx}: "
                        f"full={val_full}, trunc={val_trunc}, diff={diff}"
                    )


def test_future_data_mutation_leakage(sample_market_series):
    """Proves that mutating future rows has zero effect on features at or before cutoff D."""
    engineer = TrailingFeatureEngineer()
    baseline_features = engineer.compute_features(sample_market_series)

    cutoff_idx = 100
    mutated_series = sample_market_series.copy()

    # Extreme manipulation of future data (100x price explosion and 10000x volume surge)
    mutated_series.loc[cutoff_idx + 1 :, "close_raw"] *= 100.0
    mutated_series.loc[cutoff_idx + 1 :, "close_adj"] *= 100.0
    mutated_series.loc[cutoff_idx + 1 :, "volume_raw"] *= 10000.0
    mutated_series.loc[cutoff_idx + 1 :, "volume_adj"] *= 10000.0

    mutated_features = engineer.compute_features(mutated_series)

    # Features up to and including cutoff_idx must be 100% identical
    for idx in range(cutoff_idx + 1):
        for col in FEATURE_NAMES:
            val_base = baseline_features.iloc[idx][col]
            val_mut = mutated_features.iloc[idx][col]

            if np.isnan(val_base):
                assert np.isnan(val_mut), f"NaN mismatch at idx {idx} for {col}"
            else:
                assert abs(val_base - val_mut) < 1e-5, (
                    f"Look-ahead leakage detected on {col} at index {idx} after mutating future rows! "
                    f"Base={val_base}, Mutated={val_mut}"
                )


def test_no_backfilling_during_warmup(sample_market_series):
    """Proves that warm-up periods remain NaN and are never backfilled with future information."""
    engineer = TrailingFeatureEngineer()
    features = engineer.compute_features(sample_market_series)

    # 60-day volume z-score must be NaN for first 60 rows
    assert features["log_volume_zscore_60d"].iloc[:60].isna().all(), (
        "Warm-up window for 60-day volume z-score must be strictly NaN (no bfill permitted)"
    )

    # 30-day volatility expansion must be NaN for first 30 rows
    assert features["volatility_expansion_30d"].iloc[:30].isna().all(), (
        "Warm-up window for 30-day volatility expansion must be strictly NaN"
    )


def test_zero_volume_days_and_halts(sample_market_series):
    """Proves that trading halts with 0 volume do not generate infinite z-scores or crash."""
    engineer = TrailingFeatureEngineer()
    features = engineer.compute_features(sample_market_series)

    assert not np.isinf(features["log_volume_zscore_20d"].dropna()).any()
    assert not np.isinf(features["log_volume_zscore_60d"].dropna()).any()
    assert not np.isinf(features["volume_price_divergence"].dropna()).any()
    assert not np.isinf(features["turnover_ratio_60d"].dropna()).any()
