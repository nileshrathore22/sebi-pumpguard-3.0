"""Unit and integration tests for Phase 4: Retrospective Evaluation and Bias Audit (ADR-010)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.evaluation.backtest import RetrospectiveBacktester
from app.evaluation.metrics import (
    aggregate_evaluation_metrics,
    calculate_fpr_per_1000_stock_days,
    calculate_timing_metrics,
    merge_alerts_into_episodes,
    wilson_score_interval,
)
from app.evaluation.reconciliation_gate import (
    CasePriceReconciliationError,
    PriceReconciliationGate,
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
    width_small = wilson_score_interval(1, 2)[1] - wilson_score_interval(1, 2)[0]
    width_large = wilson_score_interval(50, 100)[1] - wilson_score_interval(50, 100)[0]
    assert width_large < width_small


def test_merge_alerts_into_episodes():
    """Verify merging consecutive or clustered alert dates into distinct operational episodes."""
    # Empty dates
    assert merge_alerts_into_episodes([]) == []

    # Consecutive days should merge into 1 episode
    dates_consecutive = [
        date(2023, 1, 5),
        date(2023, 1, 6),
        date(2023, 1, 7),
    ]
    episodes = merge_alerts_into_episodes(dates_consecutive, max_gap_days=3)
    assert len(episodes) == 1
    assert episodes[0]["episode_start"] == date(2023, 1, 5)
    assert episodes[0]["episode_end"] == date(2023, 1, 7)
    assert episodes[0]["alert_days_count"] == 3

    # Clustered days separated by 10 days should form 2 separate episodes
    dates_separated = [
        date(2023, 1, 5),
        date(2023, 1, 6),
        date(2023, 1, 20),
        date(2023, 1, 21),
    ]
    episodes_sep = merge_alerts_into_episodes(dates_separated, max_gap_days=3)
    assert len(episodes_sep) == 2
    assert episodes_sep[0]["episode_start"] == date(2023, 1, 5)
    assert episodes_sep[1]["episode_start"] == date(2023, 1, 20)


def test_timing_metrics_breakdown():
    """Verify timing calculations relative to precursor_start, window_start, and peak."""
    precursor = date(2023, 1, 1)
    win_start = date(2023, 1, 15)
    peak = date(2023, 1, 30)

    # 1. Alert during precursor before window start
    early_alert = date(2023, 1, 10)
    m_early = calculate_timing_metrics(early_alert, win_start, precursor, peak)
    assert m_early["days_from_precursor_start"] == 9
    assert m_early["days_from_window_start"] == -5
    assert m_early["days_to_peak"] == 20
    assert m_early["detection_nature"] == "ADVANCE_DETECTION_IN_PRECURSOR"

    # 2. Alert exactly on window start (concurrent)
    on_start_alert = date(2023, 1, 15)
    m_concurrent = calculate_timing_metrics(on_start_alert, win_start, precursor, peak)
    assert m_concurrent["days_from_window_start"] == 0
    assert m_concurrent["days_from_precursor_start"] == 14
    assert m_concurrent["detection_nature"] == "CONCURRENT_ON_WINDOW_START"

    # 3. Alert after window start
    late_alert = date(2023, 1, 20)
    m_late = calculate_timing_metrics(late_alert, win_start, precursor, peak)
    assert m_late["days_from_window_start"] == 5
    assert m_late["detection_nature"] == "LAGGED_DETECTION_AFTER_WINDOW_START"

    # 4. No alert fired
    m_none = calculate_timing_metrics(None, win_start, precursor, peak)
    assert m_none["detection_nature"] == "NOT_DETECTED"
    assert m_none["days_from_window_start"] is None


def test_fpr_per_1000_stock_days():
    """Verify surveillance False Positive Rate calculation per 1,000 stock-days with Wilson CI."""
    fpr, ci = calculate_fpr_per_1000_stock_days(0, 500)
    assert fpr == 0.0
    assert ci[0] == 0.0

    fpr_zero, ci_zero = calculate_fpr_per_1000_stock_days(0, 0)
    assert fpr_zero == 0.0
    assert ci_zero == [0.0, 0.0]

    fpr_5, ci_5 = calculate_fpr_per_1000_stock_days(5, 500)
    assert fpr_5 == 10.0
    assert ci_5[0] > 0.0
    assert ci_5[1] > fpr_5


def test_aggregate_evaluation_metrics_adr010():
    """Verify ADR-010 multi-level surveillance metrics with explicit denominators."""
    case_results = [
        {
            "case_id": "PUMP_01",
            "detected": True,
            "days_from_window_start": 0,
            "days_from_precursor_start": 15,
            "days_to_peak": 10,
        },
        {
            "case_id": "PUMP_02",
            "detected": False,
            "days_from_window_start": None,
            "days_from_precursor_start": None,
            "days_to_peak": None,
        },
    ]

    control_results = [
        {"case_id": "CTRL_01", "detected": False, "total_days": 250, "flagged_days": 1},
        {"case_id": "CTRL_02", "detected": True, "total_days": 250, "flagged_days": 2},
    ]

    # Assume 1 true positive alert episode and 2 false positive alert episodes
    positive_episodes = [{"episode_id": "EP_TP_01"}]
    control_episodes = [{"episode_id": "EP_FP_01"}, {"episode_id": "EP_FP_02"}]

    metrics = aggregate_evaluation_metrics(
        case_results=case_results,
        control_results=control_results,
        positive_episodes=positive_episodes,
        control_episodes=control_episodes,
    )

    # 1. Case-Level Recall
    assert metrics["case_level_recall"] == 0.5
    assert metrics["true_positive_cases"] == 1
    assert metrics["false_negative_cases"] == 1
    assert metrics["denominator_positive_cases"] == 2
    assert metrics["case_level_recall_wilson_95_ci"][0] > 0.0

    # 2. Episode-Level Precision
    assert metrics["episode_level_precision"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert metrics["true_positive_episodes"] == 1
    assert metrics["false_positive_episodes"] == 2
    assert metrics["denominator_total_alert_episodes"] == 3

    # 3. Day-Level Surveillance FPR
    assert metrics["flagged_control_stock_days"] == 3
    assert metrics["denominator_control_stock_days"] == 500
    assert metrics["fpr_per_1000_stock_days"] == 6.0


def test_minimum_history_rule_exclusion():
    """Verify that cases with <60 bars before window_start are excluded per ADR-009."""
    backtester = RetrospectiveBacktester(min_history_bars=60)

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
            "window_start": date(2023, 1, 26),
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


def test_price_reconciliation_gate():
    """Verify price reconciliation gate correctly validates SEBI printed order figures."""
    gate = PriceReconciliationGate(tolerance_pct=0.02)
    case = {"case_id": "SEBI-DOL-2019", "symbol": "DARSHANORNA.BO"}

    dates = [date(2019, 1, 7), date(2019, 1, 8)]
    # As observed in real data, Darshan Orna is split-adjusted 5:1 (raw close is ~20 vs SEBI ~100)
    mock_df = pd.DataFrame({
        "date": dates,
        "close_raw": [20.10, 21.05],
        "close_adj": [20.10, 21.05],
        "volume_raw": [582053, 413479],
    })

    # Reference data from SEBI order
    ref_data = [
        {"date": "2019-01-07", "expected_close": 100.5, "table_ref": "Order Table 24"},
        {"date": "2019-01-08", "expected_close": 105.25, "table_ref": "Order Table 24"},
    ]

    # Reconciles via clean 5:1 split ratio
    result = gate.verify_reconciliation(case, mock_df, ref_data)
    assert result["gate_passed"] is True
    assert len(result["checkpoints"]) == 2

    # Fails when expected price deviates significantly from both direct and split ratios
    bad_ref = [{"date": "2019-01-07", "expected_close": 999.0, "table_ref": "Fake Table"}]
    with pytest.raises(CasePriceReconciliationError) as exc_info:
        gate.verify_reconciliation(case, mock_df, bad_ref)
    assert "Price mismatch" in str(exc_info.value)

    # Fails when reference data is empty
    with pytest.raises(CasePriceReconciliationError) as exc_info2:
        gate.verify_reconciliation(case, mock_df, [])
    assert "No SEBI order reference price checkpoints provided" in str(exc_info2.value)
