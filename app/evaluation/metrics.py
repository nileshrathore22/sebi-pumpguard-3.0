"""Quantitative evaluation metrics for financial anomaly surveillance.

Implements ADR-010 Multi-Level Surveillance Metrics:
- Case-Level Recall: Denominator = total positive cases.
- Episode-Level Precision: Denominator = total alert episodes (consecutive flagged days merged).
- Day-Level False Positive Rate (FPR): Flagged days per 1,000 control stock-days with Wilson CIs.
- Timing metrics: Days to first alert relative to BOTH precursor_start and window_start.
"""

import math
from datetime import date
from typing import Any

import numpy as np


def wilson_score_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Calculates Wilson score confidence interval for binomial proportions.

    Essential for small sample sizes where normal approximation produces invalid bounds.
    """
    if trials <= 0:
        return (0.0, 0.0)

    if abs(confidence - 0.95) < 1e-4:
        z = 1.959963984540054
    elif abs(confidence - 0.90) < 1e-4:
        z = 1.6448536269514722
    elif abs(confidence - 0.99) < 1e-4:
        z = 2.5758293035489004
    else:
        z = 1.95996

    p_hat = float(successes) / float(trials)
    n = float(trials)
    z2 = z * z

    denom = 1.0 + (z2 / n)
    center = (p_hat + (z2 / (2.0 * n))) / denom
    spread = (z / denom) * math.sqrt(
        (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * (n * n)))
    )

    lower = max(0.0, center - spread)
    upper = min(1.0, center + spread)

    return (round(lower, 4), round(upper, 4))


def merge_alerts_into_episodes(
    alert_dates: list[date],
    max_gap_days: int = 3,
) -> list[dict[str, Any]]:
    """Merges consecutive or clustered alert dates into distinct alert episodes.

    In surveillance operations, 5 consecutive days of flags on the same stock
    represent 1 alert episode for an analyst, not 5 independent alerts.
    """
    if not alert_dates:
        return []

    sorted_dates = sorted(pd_to_date(d) for d in alert_dates)
    episodes: list[dict[str, Any]] = []

    current_start = sorted_dates[0]
    current_end = sorted_dates[0]
    current_count = 1

    for d in sorted_dates[1:]:
        # If gap is within max_gap_days calendar days, extend current episode
        if (d - current_end).days <= max_gap_days:
            current_end = d
            current_count += 1
        else:
            episodes.append({
                "episode_start": current_start,
                "episode_end": current_end,
                "alert_days_count": current_count,
                "span_calendar_days": (current_end - current_start).days + 1,
            })
            current_start = d
            current_end = d
            current_count = 1

    episodes.append({
        "episode_start": current_start,
        "episode_end": current_end,
        "alert_days_count": current_count,
        "span_calendar_days": (current_end - current_start).days + 1,
    })

    return episodes


def pd_to_date(d: Any) -> date:
    """Helper to convert date / timestamp / string to standard datetime.date."""
    if hasattr(d, "date"):
        res: date = d.date()
        return res
    if isinstance(d, str):
        import pandas as pd
        parsed: date = pd.to_datetime(d).date()
        return parsed
    if isinstance(d, date):
        return d
    raise TypeError(f"Cannot convert {type(d)} to date")


def calculate_timing_metrics(
    first_alert_date: Any,
    window_start_date: Any,
    precursor_start_date: Any = None,
    peak_date: Any = None,
) -> dict[str, Any]:
    """Calculates timing to first alert relative to precursor start, window start, and peak.

    Distinguishes advance warning from concurrent detection.
    """
    if first_alert_date is None:
        return {
            "days_from_window_start": None,
            "days_from_precursor_start": None,
            "days_to_peak": None,
            "detection_nature": "NOT_DETECTED",
        }

    alert_d = pd_to_date(first_alert_date)
    win_start_d = pd_to_date(window_start_date)

    days_from_win = (alert_d - win_start_d).days

    days_from_pre = None
    if precursor_start_date is not None:
        pre_d = pd_to_date(precursor_start_date)
        days_from_pre = (alert_d - pre_d).days

    days_to_peak = None
    if peak_date is not None:
        peak_d = pd_to_date(peak_date)
        days_to_peak = (peak_d - alert_d).days

    # Nature of detection
    if days_from_win < 0:
        nature = "ADVANCE_DETECTION_IN_PRECURSOR"
    elif days_from_win == 0:
        nature = "CONCURRENT_ON_WINDOW_START"
    else:
        nature = "LAGGED_DETECTION_AFTER_WINDOW_START"

    return {
        "days_from_window_start": days_from_win,
        "days_from_precursor_start": days_from_pre,
        "days_to_peak": days_to_peak,
        "detection_nature": nature,
    }


def calculate_fpr_per_1000_stock_days(
    flagged_control_days: int,
    total_control_days: int,
) -> tuple[float, list[float]]:
    """Calculates FPR per 1,000 stock-days with exact Wilson 95% confidence interval."""
    if total_control_days <= 0:
        return 0.0, [0.0, 0.0]

    rate = float(flagged_control_days) / float(total_control_days)
    fpr_1000 = round(rate * 1000.0, 2)

    ci_low, ci_high = wilson_score_interval(flagged_control_days, total_control_days, confidence=0.95)
    ci_1000 = [round(ci_low * 1000.0, 2), round(ci_high * 1000.0, 2)]

    return fpr_1000, ci_1000


def aggregate_evaluation_metrics(
    case_results: list[dict[str, Any]],
    control_results: list[dict[str, Any]],
    positive_episodes: list[dict[str, Any]] | None = None,
    control_episodes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Computes ADR-010 multi-level surveillance metrics with explicit denominators."""
    # 1. Case-Level Recall
    tp_cases = sum(1 for c in case_results if c.get("detected") is True)
    fn_cases = sum(1 for c in case_results if c.get("detected") is False)
    total_pos_cases = tp_cases + fn_cases

    case_recall = float(tp_cases / total_pos_cases) if total_pos_cases > 0 else 0.0
    case_recall_ci = wilson_score_interval(tp_cases, total_pos_cases)

    # 2. Episode-Level Precision
    # If explicit episode lists provided, use them; otherwise count from results
    tp_episodes = len(positive_episodes) if positive_episodes is not None else tp_cases
    fp_episodes = len(control_episodes) if control_episodes is not None else sum(
        1 for c in control_results if c.get("detected") is True
    )
    total_episodes = tp_episodes + fp_episodes

    episode_precision = (
        float(tp_episodes / total_episodes) if total_episodes > 0 else 0.0
    )
    episode_precision_ci = wilson_score_interval(tp_episodes, total_episodes)

    f1 = (
        float(2.0 * episode_precision * case_recall / (episode_precision + case_recall))
        if (episode_precision + case_recall) > 0
        else 0.0
    )

    # 3. Day-Level Surveillance FPR
    total_control_days = sum(c.get("total_days", 0) for c in control_results)
    flagged_control_days = sum(c.get("flagged_days", 0) for c in control_results)
    fpr_1000, fpr_1000_ci = calculate_fpr_per_1000_stock_days(flagged_control_days, total_control_days)

    # Timing metrics across detected positive cases
    timing_win_start = [
        c["days_from_window_start"]
        for c in case_results
        if c.get("detected") is True and c.get("days_from_window_start") is not None
    ]
    timing_precursor = [
        c["days_from_precursor_start"]
        for c in case_results
        if c.get("detected") is True and c.get("days_from_precursor_start") is not None
    ]
    timing_peak = [
        c["days_to_peak"]
        for c in case_results
        if c.get("detected") is True and c.get("days_to_peak") is not None
    ]

    return {
        # Case-Level Recall
        "case_level_recall": round(case_recall, 4),
        "case_level_recall_wilson_95_ci": list(case_recall_ci),
        "true_positive_cases": tp_cases,
        "false_negative_cases": fn_cases,
        "denominator_positive_cases": total_pos_cases,

        # Episode-Level Precision
        "episode_level_precision": round(episode_precision, 4),
        "episode_level_precision_wilson_95_ci": list(episode_precision_ci),
        "true_positive_episodes": tp_episodes,
        "false_positive_episodes": fp_episodes,
        "denominator_total_alert_episodes": total_episodes,

        # F1 Score
        "f1_score": round(f1, 4),

        # Day-Level False Positive Rate
        "fpr_per_1000_stock_days": fpr_1000,
        "fpr_per_1000_wilson_95_ci": fpr_1000_ci,
        "flagged_control_stock_days": flagged_control_days,
        "denominator_control_stock_days": total_control_days,

        # Timing relative to precursor, start, and peak
        "mean_days_from_window_start": (
            round(float(np.mean(timing_win_start)), 1) if timing_win_start else None
        ),
        "mean_days_from_precursor_start": (
            round(float(np.mean(timing_precursor)), 1) if timing_precursor else None
        ),
        "mean_days_to_peak": (
            round(float(np.mean(timing_peak)), 1) if timing_peak else None
        ),
    }
