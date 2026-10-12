"""Label-free threshold selection routine based on an alert-rate budget on non-case data."""

from typing import Any

import numpy as np
import pandas as pd

from app.core.logging import logger


class AlertRateThresholdCalibrator:
    """Calibrates surveillance flagging thresholds using a label-free alert-rate budget.

    Guarantees:
    - Zero target leakage: calibrated solely on historical non-case / normal trading data.
    - Robust to small sample sizes (n=2 confirmed cases): does not overfit F1 on sparse positive cases.
    - Budget-driven: e.g. target_alert_rate = 0.01 flags the top 1% most anomalous trading days.
    """

    def __init__(self, target_alert_rate: float = 0.01):
        """target_alert_rate: proportion of normal trading days permitted to generate alerts (default 1.0%)."""
        self.target_alert_rate = target_alert_rate

    def calibrate_threshold(self, non_case_scores: np.ndarray | pd.Series | list[float]) -> float:
        """Computes score cutoff corresponding to the top (1 - target_alert_rate) quantile on non-case data."""
        clean_scores = np.asarray(non_case_scores)
        clean_scores = clean_scores[~np.isnan(clean_scores)]

        if len(clean_scores) == 0:
            logger.warning("No non-case scores provided for calibration; using default threshold 90.0")
            return 90.0

        percentile_target = (1.0 - self.target_alert_rate) * 100.0
        threshold = float(np.percentile(clean_scores, percentile_target))
        # Ensure threshold is at least 75.0 to maintain surveillance selectivity
        threshold = max(threshold, 75.0)

        logger.info(
            f"Calibrated alert threshold: {threshold:.2f} (Target alert rate budget: {self.target_alert_rate * 100:.1f}%, "
            f"Sample size: {len(clean_scores)} normal trading days)"
        )
        return threshold

    def generate_calibration_report(self, threshold: float, non_case_scores: np.ndarray) -> dict[str, Any]:
        """Summarizes empirical alert rate and selectivity on calibration data."""
        clean = np.asarray(non_case_scores)
        clean = clean[~np.isnan(clean)]
        flagged = int((clean >= threshold).sum())
        total = max(len(clean), 1)
        empirical_rate = float(flagged / total)

        return {
            "calibrated_threshold": round(threshold, 2),
            "target_alert_rate_budget": self.target_alert_rate,
            "empirical_alert_rate": round(empirical_rate, 4),
            "flagged_normal_days_per_1000": round(empirical_rate * 1000.0, 1),
            "calibration_samples": total,
            "methodology": "label_free_quantile_budget",
        }
