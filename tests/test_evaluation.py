"""Unit and integration tests for Phase 4: Retrospective Evaluation and Bias Audit."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.evaluation.backtest import RetrospectiveBacktester
from app.evaluation.metrics import (
    aggregate_evaluation_metrics,
    calculate_fpr_per_1000_stock_days,
    calculate_lead_time,
    wilson_score_interval,
)


def test_wilson_score_interval_properties():
    """Verify statistical properties and edge cases of Wilson score confidence intervals."""
    # Boundary test: n = 0
    assert wilson_score_interval(0, 0) == (0.0, 0.0)

    # Boundary test: k = 0 (zero successes)
    low_0, high_0 = wilson_score_interval(0, 10, confidence=0.95)
    assert low_0 == 0.0
    assert 0.0 < high_0 < 0.35  # Rule of three / Wilson upper bound

    # Boundary test: k = n (100% successes)
    low_n, high_n = wilson_score_interval(10, 10, confidence=0.95)
    assert 0.65 < low_n < 1.0
    assert high_n == 1.0

    # Symmetry property: Wilson(k, n) and Wilson(n-k, n) must mirror
    low_3, high_3 = wilson_score_interval(3, 10)
    low_7, high_7 = wilson_score_interval(7, 10)
    assert abs(low_3 - (1.0 - high_7)) < 1e-4
    assert abs(high_3 - (1.0 - low_7)) < 1e-4

    # Monotonicity: larger sample size shrinks the confidence interval width
    _, high_small = wilson_score_interval(1, 2)
    _, high_large = wilson_score_interval(50, 100)
    width_small = wilson_score_interval(1, 2)[1] - wilson_score_interval(1, 2)[0]
    width_large = wilson_score_interval(50, 100)[1] - wilson_score_interval(50, 100)[0]
    assert width_large < width_small


def test_fpr_per_1000_stock_days():
    """Verify surveillance False Positive Rate calculation per 1,000 stock-days."""
    assert calculate_fpr_per_1000_stock_days(0, 500) == 0.0
    assert calculate_fpr_per_1000_stock_days(0, 0) == 0.0
    assert calculate_fpr_per_1000_stock_days(5, 500) == 10.0
    assert calculate_fpr_per_1000_stock_days(2, 1000) == 2.0


def test_lead_time_calculation():
    """Verify detection lead time relative to window start and price peak."""
    start = date(2023, 1, 10)
    first_alert = date(2023, 1, 12)
    peak = date(2023, 1, 25)

    res = calculate_lead_time(first_alert, start, peak)
    assert res["lead_time_from_start_days"] == 2  # Alerted 2 days after start
    assert res["lead_time_to_peak_days"] == 13  # Alerted 13 days before manipulation peak

    # Edge cases: missing alert or missing peak
    res_none = calculate_lead_time(None, start, peak)
    assert res_none["lead_time_from_start_days"] is None
    assert res_none["lead_time_to_peak_days"] is None


def test_aggregate_evaluation_metrics():
    """Verify aggregation of precision, recall, Wilson CIs, and FPR."""
    case_results = [
        {
            "case_id": "PUMP_01",
            "detected": True,
            "lead_time_from_start_days": 1,
            "lead_time_to_peak_days": 10,
        },
        {
            "case_id": "PUMP_02",
            "detected": False,
            "lead_time_from_start_days": None,
            "lead_time_to_peak_days": None,
        },
    ]

    control_results = [
        {"case_id": "CTRL_01", "detected": False, "total_days": 50, "flagged_days": 0},
        {"case_id": "CTRL_02", "detected": True, "total_days": 50, "flagged_days": 1},
    ]

    metrics = aggregate_evaluation_metrics(case_results, control_results)
    assert metrics["true_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["recall"] == 0.5
    assert metrics["recall_wilson_95_ci"][0] > 0.0
    assert metrics["precision"] == 0.5
    assert metrics["total_control_stock_days"] == 100
    assert metrics["flagged_control_stock_days"] == 1
    assert metrics["fpr_per_1000_stock_days"] == 10.0


def test_minimum_history_rule_exclusion():
    """Verify that cases with <60 bars before window_start are excluded per ADR-009."""
    backtester = RetrospectiveBacktester(min_history_bars=60)

    # Construct mock price dataframe with only 25 bars prior to window start
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(40)]
    mock_df = pd.DataFrame({
        "date": dates,
        "open_raw": 10.0, "high_raw": 11.0, "low_raw": 9.5, "close_raw": 10.5, "volume_raw": 1000.0,
        "open_adj": 10.0, "high_adj": 11.0, "low_adj": 9.5, "close_adj": 10.5, "volume_adj": 1000.0,
        "upper_circuit": 11.0, "lower_circuit": 9.5, "circuit_limit_pct": 0.05,
    })

    cases = [
        {
            "case_id": "SHORT_HISTORY_CASE",
            "symbol": "SHORT.NS",
            "window_start": date(2023, 1, 26),  # Only 25 days before window start
            "window_end": date(2023, 2, 5),
            "label": "positive",
        }
    ]

    res = backtester.run_backtest(
        positive_cases=cases,
        control_cases=[],
        prices_by_symbol={"SHORT.NS": mock_df},
        dry_run=True,
    )

    assert res["eligible_positive_count"] == 0
    assert res["excluded_case_count"] == 1
    assert "INSUFFICIENT_HISTORY" in res["excluded_cases"][0]["reason"]


def test_synthetic_isolation_guard():
    """Verify that synthetic cases are strictly rejected in official mode."""
    backtester = RetrospectiveBacktester()
    synth_cases = [
        {
            "case_id": "SYNTH_FAKE_PUMP",
            "symbol": "FAKE.NS",
            "window_start": date(2023, 1, 1),
            "window_end": date(2023, 1, 15),
        }
    ]

    with pytest.raises(ValueError) as exc_info:
        backtester.run_backtest(synth_cases, control_cases=[], dry_run=False)

    assert "cannot be included in official evaluation" in str(exc_info.value)


def test_embargo_sensitivity_delta():
    """Verify that sensitivity run with E=0 is executed and reported alongside E=21."""
    backtester = RetrospectiveBacktester(embargo_days=21, min_history_bars=60)

    # 150 days of stationary history
    np.random.seed(42)
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(150)]
    close = 100.0 * np.cumprod(1 + np.random.normal(0, 0.01, 150))
    mock_df = pd.DataFrame({
        "date": dates,
        "open_raw": close, "high_raw": close * 1.01, "low_raw": close * 0.99, "close_raw": close,
        "volume_raw": np.random.uniform(5000, 15000, 150),
        "open_adj": close, "high_adj": close * 1.01, "low_adj": close * 0.99, "close_adj": close,
        "volume_adj": np.random.uniform(5000, 15000, 150),
        "upper_circuit": close * 1.05, "lower_circuit": close * 0.95, "circuit_limit_pct": 0.05,
    })

    cases = [
        {
            "case_id": "TEST_CASE",
            "symbol": "TEST.NS",
            "window_start": date(2023, 4, 1),
            "window_end": date(2023, 4, 20),
            "label": "positive",
        }
    ]

    res = backtester.run_backtest(
        positive_cases=cases,
        control_cases=[],
        prices_by_symbol={"TEST.NS": mock_df},
        dry_run=True,
    )

    assert "sensitivity_no_embargo" in res
    assert res["sensitivity_no_embargo"]["embargo_days"] == 0
    assert "delta_recall" in res["sensitivity_no_embargo"]
    assert "delta_precision" in res["sensitivity_no_embargo"]
