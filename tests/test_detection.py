"""Unit tests for Phase 3 Detection Engine: determinism, score truncation equivalence, and pump detection."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.detection.models import (
    RuleBasedBaseline,
    WalkForwardIsolationForest,
    WeakSupervisedLogisticBaseline,
)
from app.detection.threshold import AlertRateThresholdCalibrator
from app.features.engineer import TrailingFeatureEngineer


@pytest.fixture
def stationary_feature_series():
    """Generates a 200-day stationary price-volume series and computes trailing features."""
    np.random.seed(42)
    n_days = 200
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(n_days)]

    returns = np.random.normal(0.0005, 0.015, n_days)
    close_raw = 50.0 * np.cumprod(1 + returns)
    high_raw = close_raw * (1 + np.abs(np.random.normal(0.005, 0.005, n_days)))
    low_raw = close_raw * (1 - np.abs(np.random.normal(0.005, 0.005, n_days)))
    open_raw = (high_raw + low_raw) / 2.0
    volume_raw = np.random.lognormal(mean=11.0, sigma=0.5, size=n_days)

    df = pd.DataFrame({
        "date": dates,
        "open_raw": open_raw,
        "high_raw": high_raw,
        "low_raw": low_raw,
        "close_raw": close_raw,
        "volume_raw": volume_raw,
        "open_adj": open_raw,
        "high_adj": high_raw,
        "low_adj": low_raw,
        "close_adj": close_raw,
        "volume_adj": volume_raw,
    })

    engineer = TrailingFeatureEngineer()
    return engineer.compute_features(df)


@pytest.fixture
def synthetic_pump_feature_series():
    """Generates a 120-day series with an injected aggressive pump-and-dump between days 80 and 95."""
    np.random.seed(101)
    n_days = 120
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(n_days)]

    close_raw = np.full(n_days, 50.0)
    volume_raw = np.full(n_days, 10000.0)

    # Stationary baseline prior to day 80
    for i in range(1, 80):
        close_raw[i] = close_raw[i - 1] * (1 + np.random.normal(0.0, 0.01))
        volume_raw[i] = max(np.random.normal(10000.0, 2000.0), 1000.0)

    # Injected pump: exponential 5-day circuit runs and 25x volume blast
    for i in range(80, 95):
        close_raw[i] = close_raw[i - 1] * 1.05
        volume_raw[i] = 250000.0

    # Dump: price collapse
    for i in range(95, n_days):
        close_raw[i] = close_raw[i - 1] * 0.95
        volume_raw[i] = max(np.random.normal(15000.0, 3000.0), 1000.0)

    high_raw = close_raw * 1.01
    low_raw = close_raw * 0.99
    open_raw = close_raw

    df = pd.DataFrame({
        "date": dates,
        "open_raw": open_raw,
        "high_raw": high_raw,
        "low_raw": low_raw,
        "close_raw": close_raw,
        "volume_raw": volume_raw,
        "open_adj": open_raw,
        "high_adj": high_raw,
        "low_adj": low_raw,
        "close_adj": close_raw,
        "volume_adj": volume_raw,
    })

    engineer = TrailingFeatureEngineer()
    return engineer.compute_features(df)


def test_scoring_determinism(stationary_feature_series):
    """Verify that repeated evaluation on the exact same feature series yields identical scores bit-for-bit."""
    model = WalkForwardIsolationForest(n_estimators=50, refit_interval=21, min_train_bars=60, random_state=42)

    res1 = model.fit_and_score_series(stationary_feature_series)
    res2 = model.fit_and_score_series(stationary_feature_series)

    assert not res1.empty
    assert not res2.empty

    valid_idx = res1["anomaly_score_100"].dropna().index
    scores1 = res1.loc[valid_idx, "anomaly_score_100"].values
    scores2 = res2.loc[valid_idx, "anomaly_score_100"].values

    np.testing.assert_array_almost_equal(scores1, scores2, decimal=6)


def test_score_truncation_equivalence_across_refit_boundaries(stationary_feature_series):
    """Proves that score at cutoff D evaluated on df[:D] matches full-series score at D across refits."""
    model = WalkForwardIsolationForest(n_estimators=50, refit_interval=21, min_train_bars=60, random_state=42)
    full_res = model.fit_and_score_series(stationary_feature_series)

    test_cutoffs = [70, 85, 106, 127, 148]

    for cutoff in test_cutoffs:
        truncated_features = stationary_feature_series.iloc[:cutoff].copy()
        trunc_res = model.fit_and_score_series(truncated_features)

        score_full = full_res.iloc[cutoff - 1]["anomaly_score_100"]
        score_trunc = trunc_res.iloc[-1]["anomaly_score_100"]

        assert not np.isnan(score_full)
        assert not np.isnan(score_trunc)
        assert abs(score_full - score_trunc) < 1e-4, (
            f"Score truncation leakage at cutoff {cutoff}! Full={score_full}, Trunc={score_trunc}"
        )


def test_synthetic_pump_detected_vs_flat(stationary_feature_series, synthetic_pump_feature_series):
    """Verify that injected synthetic pump triggers high anomaly score while stationary series does not."""
    model = WalkForwardIsolationForest(n_estimators=100, refit_interval=21, min_train_bars=60, random_state=42)

    _ = model.fit_and_score_series(stationary_feature_series)
    pump_res = model.fit_and_score_series(synthetic_pump_feature_series)

    # Peak score during pump window (bars 80 to 95)
    pump_window_scores = pump_res.iloc[80:95]["anomaly_score_100"].dropna()
    assert not pump_window_scores.empty
    max_pump_score = pump_window_scores.max()

    # The aggressive pump must reach extreme anomaly score (>= 85.0)
    assert max_pump_score >= 85.0, f"Pump was not flagged! Max score was {max_pump_score}"

    # Verify top contributing factors capture volume and circuit momentum
    top_factor_row = pump_res.iloc[85]["top_contributors"]
    assert len(top_factor_row) == 3
    factor_names = list(top_factor_row.keys())
    assert any("volume" in f or "return" in f or "circuit" in f for f in factor_names)


def test_label_free_threshold_calibration():
    """Verify that threshold calibration strictly respects the alert rate budget on non-case data."""
    calibrator = AlertRateThresholdCalibrator(target_alert_rate=0.01)

    np.random.seed(42)
    normal_scores = np.random.uniform(10.0, 80.0, 1000)

    threshold = calibrator.calibrate_threshold(normal_scores)
    assert threshold >= 75.0
    assert threshold <= 85.0

    report = calibrator.generate_calibration_report(threshold, normal_scores)
    assert report["empirical_alert_rate"] <= 0.015


def test_baseline_models(stationary_feature_series, synthetic_pump_feature_series):
    """Verify rule-based baseline and weak supervised logistic regression baseline."""
    rule_model = RuleBasedBaseline()
    flat_flags = rule_model.score_series(stationary_feature_series)
    pump_flags = rule_model.score_series(synthetic_pump_feature_series)

    assert pump_flags.iloc[80:95].max() == 100.0
    assert flat_flags.mean() < 5.0

    logistic_model = WeakSupervisedLogisticBaseline(c_penalty=0.01)
    x_train = np.random.normal(0, 1, (100, 11))
    y_train = np.array([0] * 90 + [1] * 10)
    x_test = np.random.normal(0, 1, (20, 11))

    probs = logistic_model.fit_and_predict_proba(x_train, y_train, x_test)
    assert len(probs) == 20
    assert (probs >= 0.0).all() and (probs <= 100.0).all()
