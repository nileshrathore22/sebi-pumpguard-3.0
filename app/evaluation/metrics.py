"""Quantitative evaluation metrics for financial anomaly surveillance.

Implements:
- Wilson score confidence intervals for small-sample precision and recall.
- False Positive Rate (FPR) quantified as flagged days per 1,000 stock-days on negative controls.
- Detection lead times (relative to window start and price peak).
- Alert rates and comprehensive surveillance performance reporting.
"""

import math
from typing import Any

import numpy as np


def wilson_score_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Calculates Wilson score confidence interval for binomial proportions.

    Essential for small sample sizes (e.g. n=2 to 20 enforcement cases) where standard
    normal approximation intervals fail and produce impossible bounds [<0 or >1].

    Formula:
    center = (p_hat + z^2 / (2n)) / (1 + z^2 / n)
    margin = (z / (1 + z^2 / n)) * sqrt((p_hat * (1 - p_hat) / n) + (z^2 / (4n^2)))
    """
    if trials <= 0:
        return (0.0, 0.0)

    # Standard normal quantile for confidence level
    # 95% -> 1.95996, 90% -> 1.64485, 99% -> 2.57583
    if abs(confidence - 0.95) < 1e-4:
        z = 1.959963984540054
    elif abs(confidence - 0.90) < 1e-4:
        z = 1.6448536269514722
    elif abs(confidence - 0.99) < 1e-4:
        z = 2.5758293035489004
    else:
        # Fallback approximation using 1.96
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


def calculate_fpr_per_1000_stock_days(
    flagged_control_days: int,
    total_control_days: int,
) -> float:
    """Calculates False Positive Rate as flagged days per 1,000 stock-days on matched controls.

    In quantitative surveillance (e.g. SEBI IMAS / FINRA Radar), reporting traditional FPR
    (FP / (FP + TN)) is deceptive because legitimate days constitute >99.5% of trading history.
    Reporting flagged days per 1,000 stock-days measures true operational surveillance burden.
    """
    if total_control_days <= 0:
        return 0.0
    return round((float(flagged_control_days) / float(total_control_days)) * 1000.0, 2)


def calculate_lead_time(
    first_alert_date: Any,
    window_start_date: Any,
    peak_date: Any = None,
) -> dict[str, int | None]:
    """Calculates detection lead time metrics in calendar/trading days.

    - lead_time_from_start_days: days from window_start to first alert (0 = detected on start day).
    - lead_time_to_peak_days: days from first alert to manipulation peak (positive = alerted BEFORE peak).
    """
    if first_alert_date is None or window_start_date is None:
        return {
            "lead_time_from_start_days": None,
            "lead_time_to_peak_days": None,
        }

    # Ensure date arithmetic
    if hasattr(first_alert_date, "date"):
        first_alert_date = first_alert_date.date()
    if hasattr(window_start_date, "date"):
        window_start_date = window_start_date.date()

    delta_start = (first_alert_date - window_start_date).days

    delta_peak = None
    if peak_date is not None:
        if hasattr(peak_date, "date"):
            peak_date = peak_date.date()
        delta_peak = (peak_date - first_alert_date).days

    return {
        "lead_time_from_start_days": int(delta_start),
        "lead_time_to_peak_days": int(delta_peak) if delta_peak is not None else None,
    }


def aggregate_evaluation_metrics(
    case_results: list[dict[str, Any]],
    control_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Computes comprehensive evaluation metrics with Wilson score confidence intervals."""
    # Positive case stats
    tp = sum(1 for c in case_results if c.get("detected") is True)
    fn = sum(1 for c in case_results if c.get("detected") is False)
    total_positives = tp + fn

    # Matched negative control stats
    fp_cases = sum(1 for c in control_results if c.get("detected") is True)
    tn_cases = sum(1 for c in control_results if c.get("detected") is False)
    total_controls = fp_cases + tn_cases

    # Day-level control stats for surveillance FPR
    total_control_days = sum(c.get("total_days", 0) for c in control_results)
    flagged_control_days = sum(c.get("flagged_days", 0) for c in control_results)

    # Lead times for detected positive cases
    start_lead_times = [
        c["lead_time_from_start_days"]
        for c in case_results
        if c.get("detected") is True and c.get("lead_time_from_start_days") is not None
    ]
    peak_lead_times = [
        c["lead_time_to_peak_days"]
        for c in case_results
        if c.get("detected") is True and c.get("lead_time_to_peak_days") is not None
    ]

    # Precision, Recall, F1
    recall = float(tp / total_positives) if total_positives > 0 else 0.0
    precision = float(tp / (tp + fp_cases)) if (tp + fp_cases) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    recall_ci = wilson_score_interval(tp, total_positives)
    precision_ci = wilson_score_interval(tp, tp + fp_cases)

    fpr_1000 = calculate_fpr_per_1000_stock_days(flagged_control_days, total_control_days)

    return {
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives_cases": fp_cases,
        "true_negatives_cases": tn_cases,
        "total_positive_cases": total_positives,
        "total_control_cases": total_controls,
        "recall": round(recall, 4),
        "recall_wilson_95_ci": list(recall_ci),
        "precision": round(precision, 4),
        "precision_wilson_95_ci": list(precision_ci),
        "f1_score": round(f1, 4),
        "total_control_stock_days": total_control_days,
        "flagged_control_stock_days": flagged_control_days,
        "fpr_per_1000_stock_days": fpr_1000,
        "mean_lead_time_from_start_days": (
            round(float(np.mean(start_lead_times)), 1) if start_lead_times else None
        ),
        "median_lead_time_from_start_days": (
            round(float(np.median(start_lead_times)), 1) if start_lead_times else None
        ),
        "mean_lead_time_to_peak_days": (
            round(float(np.mean(peak_lead_times)), 1) if peak_lead_times else None
        ),
        "median_lead_time_to_peak_days": (
            round(float(np.median(peak_lead_times)), 1) if peak_lead_times else None
        ),
    }
