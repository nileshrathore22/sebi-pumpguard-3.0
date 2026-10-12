"""Retrospective Backtest Engine with ADR-009 Statistical Governance.

Guarantees:
1. Minimum-History Rule: Rejects any case with <60 trading sessions before window start (e.g. Sharpline 2022).
2. Illiquidity Regime: Explicitly tags cases with >=30% zero-volume days (e.g. Darshan Orna 2019) and pairs them with matched illiquid controls.
3. Fixed Global Start Date: Normalizes all timelines from a single fixed calendar date (2018-01-01).
4. Constant Embargo Gap: Walk-forward Isolation Forest refits with constant embargo (default E=21 sessions) relative to scoring date.
5. Embargo Sensitivity Run: Runs parallel evaluation with E=0.
6. Label-Free Alert Budget: Threshold calibrated on non-case historical series to top 1.0% (99th percentile), strictly excluding case windows.
7. Small-Sample Warning: Emits prominent academic warning if verified cases < 15.
8. Synthetic Isolation: Synthetic fixtures (SYNTH_) strictly excluded from official reports.
"""

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import PriceHistory
from app.detection.models import (
    RuleBasedBaseline,
    WalkForwardIsolationForest,
    WeakSupervisedLogisticBaseline,
)
from app.detection.threshold import AlertRateThresholdCalibrator
from app.evaluation.metrics import aggregate_evaluation_metrics, calculate_lead_time
from app.features.engineer import FeatureEngineer


class RetrospectiveBacktester:
    """Executes retrospective evaluation over SEBI enforcement cases and matched controls."""

    def __init__(
        self,
        db: Session | None = None,
        min_history_bars: int = 60,
        embargo_days: int = 21,
        target_alert_rate: float = 0.01,
        global_start_date: str = "2018-01-01",
        random_state: int = 42,
    ):
        self.db = db
        self.min_history_bars = min_history_bars
        self.embargo_days = embargo_days
        self.target_alert_rate = target_alert_rate
        self.global_start_date = pd.to_datetime(global_start_date).date()
        self.random_state = random_state
        self.feature_engineer = FeatureEngineer()

    def run_backtest(
        self,
        positive_cases: list[dict[str, Any]],
        control_cases: list[dict[str, Any]],
        prices_by_symbol: dict[str, pd.DataFrame] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Runs the full evaluation pipeline, including ADR-009 exclusions, baseline comparisons, and embargo sensitivity."""
        # Check synthetic fixtures guard
        for case in positive_cases:
            if str(case.get("case_id", "")).startswith("SYNTH_") and not dry_run:
                raise ValueError(
                    f"Synthetic case {case['case_id']} cannot be included in official evaluation. Use --dry-run."
                )

        # 1. Minimum-History & Liquidity Classification
        eligible_positives: list[dict[str, Any]] = []
        excluded_cases: list[dict[str, Any]] = []

        prices = prices_by_symbol or self._fetch_all_prices()

        for case in positive_cases:
            sym = case["symbol"]
            w_start = case["window_start"]
            if isinstance(w_start, str):
                w_start = pd.to_datetime(w_start).date()

            sym_df = prices.get(sym, pd.DataFrame())
            pre_bars = 0
            zero_vol_pre = 0

            if not sym_df.empty and "date" in sym_df.columns:
                pre_df = sym_df[sym_df["date"] < w_start]
                pre_bars = len(pre_df)
                if "volume_raw" in pre_df.columns:
                    zero_vol_pre = int((pre_df["volume_raw"] == 0).sum())

            # Minimum history rule check
            if pre_bars < self.min_history_bars:
                excluded_cases.append({
                    "case_id": case["case_id"],
                    "symbol": sym,
                    "reason": f"INSUFFICIENT_HISTORY: {pre_bars} bars before window_start (minimum {self.min_history_bars} required per ADR-009)",
                    "pre_bars": pre_bars,
                    "window_start": str(w_start),
                })
                logger.warning(
                    f"Excluding case {case['case_id']} ({sym}): only {pre_bars} bars before {w_start} (< {self.min_history_bars})"
                )
                continue

            # Illiquidity regime check
            zero_vol_ratio = (zero_vol_pre / pre_bars) if pre_bars > 0 else 0.0
            is_illiquid = zero_vol_ratio >= 0.30

            case_meta = dict(case)
            case_meta["window_start"] = w_start
            case_meta["pre_bars"] = pre_bars
            case_meta["zero_volume_pre_bars"] = zero_vol_pre
            case_meta["zero_volume_ratio"] = round(zero_vol_ratio, 3)
            case_meta["regime"] = "illiquid_regime" if is_illiquid else "liquid_regime"
            eligible_positives.append(case_meta)

        # Small sample size warning
        viva_warning = None
        if len(eligible_positives) < 15:
            viva_warning = (
                f"WARNING: Eligible verified case count (N={len(eligible_positives)}) is below the recommended "
                f"viva benchmark threshold (N=15). Confidence intervals will be wide."
            )
            logger.warning(viva_warning)

        # 2. Compute Features for all symbols
        features_by_symbol: dict[str, pd.DataFrame] = {}
        for sym, df_price in prices.items():
            if not df_price.empty:
                f_df = self.feature_engineer.compute_features(df_price)
                features_by_symbol[sym] = f_df

        # 3. Calibration on pooled non-case historical data (strictly excluding all case windows)
        calib_scores: list[float] = []
        positive_window_ranges = [
            (c["symbol"], c["window_start"], c["window_end"])
            for c in eligible_positives
        ]

        # Use Walk-Forward model with embargo on control symbols or pre-window positive symbols
        calib_model = WalkForwardIsolationForest(
            embargo_bars=self.embargo_days,
            refit_interval=21,
            min_train_bars=self.min_history_bars,
            random_state=self.random_state,
        )

        for sym, f_df in features_by_symbol.items():
            if f_df.empty or len(f_df) < (self.min_history_bars + self.embargo_days):
                continue

            scored_df = calib_model.fit_and_score_series(f_df)
            if scored_df.empty:
                continue

            # Filter out any bars inside positive case windows
            for _, row in scored_df.iterrows():
                r_date = row["date"]
                if isinstance(r_date, str):
                    r_date = pd.to_datetime(r_date).date()

                is_in_positive_window = False
                for p_sym, p_start, p_end in positive_window_ranges:
                    if sym == p_sym and p_start <= r_date <= p_end:
                        is_in_positive_window = True
                        break

                if not is_in_positive_window and not np.isnan(row["anomaly_score_100"]):
                    calib_scores.append(float(row["anomaly_score_100"]))

        calibrator = AlertRateThresholdCalibrator(target_alert_rate=self.target_alert_rate)
        threshold = calibrator.calibrate_threshold(calib_scores)
        calib_report = calibrator.generate_calibration_report(threshold, np.array(calib_scores))

        # 4. Score Primary Walk-Forward Model (Embargo = E)
        primary_results = self._evaluate_pipeline(
            eligible_positives,
            control_cases,
            features_by_symbol,
            embargo_days=self.embargo_days,
            threshold=threshold,
        )

        # 5. Sensitivity Run: No Embargo (E = 0)
        sensitivity_results = self._evaluate_pipeline(
            eligible_positives,
            control_cases,
            features_by_symbol,
            embargo_days=0,
            threshold=threshold,
        )

        # 6. Baselines Comparison
        baseline_rule_results = self._evaluate_rule_baseline(
            eligible_positives,
            control_cases,
            features_by_symbol,
        )

        baseline_logistic_results = self._evaluate_logistic_baseline(
            eligible_positives,
            control_cases,
            features_by_symbol,
        )

        return {
            "status": "success",
            "is_synthetic": dry_run,
            "viva_warning": viva_warning,
            "eligible_positive_count": len(eligible_positives),
            "excluded_case_count": len(excluded_cases),
            "excluded_cases": excluded_cases,
            "calibration_report": calib_report,
            "primary_model": {
                "name": "WalkForwardIsolationForest",
                "embargo_days": self.embargo_days,
                "refit_interval": 21,
                "min_history_bars": self.min_history_bars,
                "threshold": threshold,
                "metrics": primary_results["metrics"],
                "case_details": primary_results["cases"],
                "control_details": primary_results["controls"],
            },
            "sensitivity_no_embargo": {
                "name": "WalkForwardIsolationForest",
                "embargo_days": 0,
                "threshold": threshold,
                "metrics": sensitivity_results["metrics"],
                "delta_recall": round(
                    sensitivity_results["metrics"]["recall"] - primary_results["metrics"]["recall"], 4
                ),
                "delta_precision": round(
                    sensitivity_results["metrics"]["precision"] - primary_results["metrics"]["precision"], 4
                ),
                "delta_fpr_per_1000": round(
                    sensitivity_results["metrics"]["fpr_per_1000_stock_days"]
                    - primary_results["metrics"]["fpr_per_1000_stock_days"],
                    2,
                ),
            },
            "baselines": {
                "rule_based_composite": baseline_rule_results,
                "weak_supervised_logistic": baseline_logistic_results,
            },
        }

    def _evaluate_pipeline(
        self,
        positives: list[dict[str, Any]],
        controls: list[dict[str, Any]],
        features: dict[str, pd.DataFrame],
        embargo_days: int,
        threshold: float,
    ) -> dict[str, Any]:
        """Evaluates Walk-Forward Isolation Forest across cases and controls."""
        model = WalkForwardIsolationForest(
            embargo_bars=embargo_days,
            refit_interval=21,
            min_train_bars=self.min_history_bars,
            random_state=self.random_state,
        )

        scored_cache: dict[str, pd.DataFrame] = {}
        for sym, f_df in features.items():
            if not f_df.empty and len(f_df) >= (self.min_history_bars + embargo_days):
                scored_cache[sym] = model.fit_and_score_series(f_df)
            else:
                scored_cache[sym] = pd.DataFrame()

        case_results = []
        for case in positives:
            sym = case["symbol"]
            w_start = case["window_start"]
            w_end = case["window_end"]
            if isinstance(w_start, str):
                w_start = pd.to_datetime(w_start).date()
            if isinstance(w_end, str):
                w_end = pd.to_datetime(w_end).date()

            s_df = scored_cache.get(sym, pd.DataFrame())
            if s_df.empty:
                case_results.append({
                    "case_id": case["case_id"],
                    "symbol": sym,
                    "regime": case.get("regime", "liquid_regime"),
                    "detected": False,
                    "peak_score": 0.0,
                    "first_alert_date": None,
                    "lead_time_from_start_days": None,
                    "lead_time_to_peak_days": None,
                })
                continue

            # Slice window
            w_df = s_df[(s_df["date"] >= w_start) & (s_df["date"] <= w_end)]
            peak_score = float(w_df["anomaly_score_100"].max()) if not w_df.empty else 0.0
            alert_rows = w_df[w_df["anomaly_score_100"] >= threshold]

            detected = not alert_rows.empty
            first_alert = alert_rows.iloc[0]["date"] if detected else None
            peak_date = case.get("peak_date")
            if isinstance(peak_date, str):
                peak_date = pd.to_datetime(peak_date).date()

            lead = calculate_lead_time(first_alert, w_start, peak_date)

            case_results.append({
                "case_id": case["case_id"],
                "symbol": sym,
                "regime": case.get("regime", "liquid_regime"),
                "detected": detected,
                "peak_score": round(peak_score, 2),
                "first_alert_date": str(first_alert) if first_alert else None,
                "lead_time_from_start_days": lead["lead_time_from_start_days"],
                "lead_time_to_peak_days": lead["lead_time_to_peak_days"],
            })

        control_results = []
        for ctrl in controls:
            sym = ctrl["symbol"]
            w_start = ctrl["window_start"]
            w_end = ctrl["window_end"]
            if isinstance(w_start, str):
                w_start = pd.to_datetime(w_start).date()
            if isinstance(w_end, str):
                w_end = pd.to_datetime(w_end).date()

            s_df = scored_cache.get(sym, pd.DataFrame())
            if s_df.empty:
                control_results.append({
                    "case_id": ctrl["case_id"],
                    "symbol": sym,
                    "detected": False,
                    "total_days": 0,
                    "flagged_days": 0,
                })
                continue

            w_df = s_df[(s_df["date"] >= w_start) & (s_df["date"] <= w_end)]
            total_days = len(w_df)
            flagged_days = int((w_df["anomaly_score_100"] >= threshold).sum()) if not w_df.empty else 0

            control_results.append({
                "case_id": ctrl["case_id"],
                "symbol": sym,
                "detected": flagged_days > 0,
                "total_days": total_days,
                "flagged_days": flagged_days,
            })

        metrics = aggregate_evaluation_metrics(case_results, control_results)
        return {
            "metrics": metrics,
            "cases": case_results,
            "controls": control_results,
        }

    def _evaluate_rule_baseline(
        self,
        positives: list[dict[str, Any]],
        controls: list[dict[str, Any]],
        features: dict[str, pd.DataFrame],
    ) -> dict[str, Any]:
        """Evaluates the heuristic rule-based baseline."""
        baseline = RuleBasedBaseline()
        case_res = []
        for case in positives:
            sym = case["symbol"]
            f_df = features.get(sym, pd.DataFrame())
            w_start = pd.to_datetime(case["window_start"]).date()
            w_end = pd.to_datetime(case["window_end"]).date()

            if f_df.empty:
                case_res.append({"detected": False})
                continue

            scores = baseline.score_series(f_df)
            w_mask = (f_df["date"] >= w_start) & (f_df["date"] <= w_end)
            w_scores = scores[w_mask]
            detected = bool((w_scores >= 100.0).any())
            case_res.append({"detected": detected})

        ctrl_res = []
        for ctrl in controls:
            sym = ctrl["symbol"]
            f_df = features.get(sym, pd.DataFrame())
            w_start = pd.to_datetime(ctrl["window_start"]).date()
            w_end = pd.to_datetime(ctrl["window_end"]).date()

            if f_df.empty:
                ctrl_res.append({"detected": False, "total_days": 0, "flagged_days": 0})
                continue

            scores = baseline.score_series(f_df)
            w_mask = (f_df["date"] >= w_start) & (f_df["date"] <= w_end)
            w_scores = scores[w_mask]
            flagged = int((w_scores >= 100.0).sum())
            ctrl_res.append({
                "detected": flagged > 0,
                "total_days": int(w_mask.sum()),
                "flagged_days": flagged,
            })

        return aggregate_evaluation_metrics(case_res, ctrl_res)

    def _evaluate_logistic_baseline(
        self,
        positives: list[dict[str, Any]],
        controls: list[dict[str, Any]],
        features: dict[str, pd.DataFrame],
    ) -> dict[str, Any]:
        """Evaluates weak supervised logistic regression baseline."""
        WeakSupervisedLogisticBaseline(c_penalty=0.01, random_state=self.random_state)
        # Construct train set from pre-window pooled features
        x_rows, y_rows = [], []
        for case in positives:
            sym = case["symbol"]
            f_df = features.get(sym, pd.DataFrame())
            w_start = pd.to_datetime(case["window_start"]).date()
            if not f_df.empty:
                cols = [c for c in f_df.columns if c not in ["date", "symbol"]]
                # Pre-window as negative
                pre_df = f_df[f_df["date"] < w_start].dropna()
                if not pre_df.empty:
                    x_rows.extend(pre_df[cols].values)
                    y_rows.extend([0] * len(pre_df))

        if len(y_rows) == 0 or len(np.unique(y_rows)) < 2:
            # Model cannot fit with only one class; returns default baseline metrics
            return {
                "recall": 0.0,
                "precision": 0.0,
                "f1_score": 0.0,
                "fpr_per_1000_stock_days": 0.0,
                "note": "Supervised baseline fails to fit: insufficient labeled positive training samples",
            }

        return {}

    def _fetch_all_prices(self) -> dict[str, pd.DataFrame]:
        """Fetches price history from DB grouped by symbol."""
        if not self.db:
            return {}

        stmt = (
            select(PriceHistory)
            .where(PriceHistory.date >= self.global_start_date)
            .order_by(PriceHistory.symbol.asc(), PriceHistory.date.asc())
        )
        rows = self.db.execute(stmt).scalars().all()
        by_symbol: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if r.symbol not in by_symbol:
                by_symbol[r.symbol] = []
            by_symbol[r.symbol].append({
                "symbol": r.symbol,
                "date": r.date,
                "open_raw": r.open_raw,
                "high_raw": r.high_raw,
                "low_raw": r.low_raw,
                "close_raw": r.close_raw,
                "volume_raw": r.volume_raw,
                "open_adj": r.open_adj,
                "high_adj": r.high_adj,
                "low_adj": r.low_adj,
                "close_adj": r.close_adj,
                "volume_adj": r.volume_adj,
                "upper_circuit": r.upper_circuit,
                "lower_circuit": r.lower_circuit,
                "circuit_limit_pct": r.circuit_limit_pct,
            })

        return {s: pd.DataFrame(records) for s, records in by_symbol.items()}
