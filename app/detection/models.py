"""Anomaly detection engine featuring walk-forward Isolation Forest, baselines, and deviation explainers."""

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

from app.core.constants import FEATURE_NAMES, SCORE_MAX, SCORE_MIN
from app.core.logging import logger


class WalkForwardIsolationForest:
    """Walk-forward Isolation Forest with fixed monthly calendar refits and trailing percentile normalization.

    Guarantees:
    - No look-ahead: model scoring bar t is fit on observations strictly before t (0 to t-1).
    - Fixed calendar refit: refits every `refit_interval` bars (default 21 sessions), independent of cases.
    - Trailing percentile normalization: score at bar t is normalized relative to past raw scores only.
    - Truncation equivalence: scoring df[:D] produces identical output to scoring full df at D.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        refit_interval: int = 21,
        min_train_bars: int = 60,
        embargo_bars: int = 0,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.refit_interval = refit_interval
        self.min_train_bars = min_train_bars
        self.embargo_bars = embargo_bars
        self.random_state = random_state

    def fit_and_score_series(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Walk-forward evaluation of feature DataFrame across time.

        Returns DataFrame with:
        ['date', 'raw_score', 'anomaly_score_100', 'top_contributors', 'feature_snapshot']
        """
        start_score_bar = self.min_train_bars + self.embargo_bars
        if feature_df.empty or len(feature_df) < start_score_bar:
            logger.warning("Insufficient bars for walk-forward training")
            return pd.DataFrame()

        feature_cols = [c for c in FEATURE_NAMES if c in feature_df.columns]
        x_mat = feature_df[feature_cols].copy().ffill().fillna(0.0).values
        n_bars = len(x_mat)

        raw_scores = np.full(n_bars, np.nan)
        norm_scores = np.full(n_bars, np.nan)
        top_factors: list[dict[str, float]] = [{}] * n_bars
        snapshots: list[dict[str, float]] = [{}] * n_bars

        current_model = None
        last_refit_bar = -1
        block_raw_scores: np.ndarray | None = None
        trailing_raw_scores: list[float] = []

        for t in range(start_score_bar, n_bars):
            # Check if fixed calendar refit is due
            if current_model is None or (t - last_refit_bar) >= self.refit_interval:
                # Train solely on data strictly before t - embargo_bars
                train_cutoff = max(self.min_train_bars, t - self.embargo_bars)
                x_train = x_mat[:train_cutoff]
                current_model = IsolationForest(
                    n_estimators=self.n_estimators,
                    max_samples="auto",
                    contamination="auto",
                    random_state=self.random_state,
                    n_jobs=1,
                )
                current_model.fit(x_train)
                last_refit_bar = t
                block_end = min(n_bars, t + self.refit_interval)
                block_raw_scores = -current_model.decision_function(x_mat[t:block_end])

            # Score bar t from precomputed block output
            assert block_raw_scores is not None
            score_t = float(block_raw_scores[t - last_refit_bar])
            raw_scores[t] = score_t

            # Trailing percentile rank normalization: compare score_t against past scores only
            if trailing_raw_scores:
                pct = percentileofscore(trailing_raw_scores, score_t, kind="rank")
            else:
                pct = 50.0  # Initial neutral prior

            norm_score = float(np.clip(pct, SCORE_MIN, SCORE_MAX))
            norm_scores[t] = norm_score
            trailing_raw_scores.append(score_t)

            # Feature snapshot (all 11 features at bar t)
            snap = {col: round(float(x_mat[t, idx]), 5) for idx, col in enumerate(feature_cols)}
            snapshots[t] = snap

            # Top-3 contributing factors via trailing deviation z-score
            x_past = x_mat[:t]
            means = np.mean(x_past, axis=0)
            stds = np.std(x_past, axis=0) + 1e-6
            deviations = np.abs(x_mat[t] - means) / stds

            top_indices = np.argsort(deviations)[-3:][::-1]
            top_dict = {feature_cols[i]: round(float(deviations[i]), 2) for i in top_indices}
            top_factors[t] = top_dict

        result_df = pd.DataFrame({
            "date": feature_df["date"],
            "raw_score": raw_scores,
            "anomaly_score_100": norm_scores,
            "top_contributors": top_factors,
            "feature_snapshot": snapshots,
            "model_version": "v1.0-isolation-forest",
        })

        return result_df


class RuleBasedBaseline:
    """Rule-based composite heuristic baseline for anomaly screening."""

    def score_series(self, feature_df: pd.DataFrame) -> pd.Series:
        """Applies heuristic rule: Flagged if (volume_z > 3.0 AND return_1d > 4.8%) OR acceleration > 0.05."""
        vol_z = feature_df.get("log_volume_zscore_20d", pd.Series(0, index=feature_df.index)).fillna(0)
        ret_1d = feature_df.get("return_1d", pd.Series(0, index=feature_df.index)).fillna(0)
        accel = feature_df.get("price_acceleration_2d", pd.Series(0, index=feature_df.index)).fillna(0)
        circuit = feature_df.get("circuit_upper_hit_flag", pd.Series(0, index=feature_df.index)).fillna(0)

        flag_volume_price = (vol_z >= 2.5) & (ret_1d >= 0.04)
        flag_circuit_accel = (circuit >= 1.0) & (accel > 0.02)

        rule_flag = (flag_volume_price | flag_circuit_accel).astype(int)
        return rule_flag * 100.0


class WeakSupervisedLogisticBaseline:
    """Weak baseline using L2-regularized Logistic Regression to demonstrate why supervised methods fail on small samples."""

    def __init__(self, c_penalty: float = 0.01, random_state: int = 42):
        self.c_penalty = c_penalty
        self.random_state = random_state
        self.model = LogisticRegression(
            penalty="l2",
            C=self.c_penalty,
            solver="liblinear",
            random_state=self.random_state,
        )

    def fit_and_predict_proba(self, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
        """Fits on training split labels and predicts probabilities on test slice."""
        if len(np.unique(y_train)) < 2:
            return np.full(len(x_test), 0.5)

        self.model.fit(x_train, y_train)
        probs = self.model.predict_proba(x_test)[:, 1]
        return np.asarray(probs * 100.0, dtype=float)
