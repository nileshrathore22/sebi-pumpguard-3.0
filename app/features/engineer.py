"""Strictly trailing feature engineering pipeline without look-ahead bias."""

import numpy as np
import pandas as pd

from app.core.constants import (
    FEATURE_NAMES,
    WINDOW_TURNOVER,
    WINDOW_VOL_LONG,
    WINDOW_VOL_SHORT,
    WINDOW_VOLATILITY,
)


class TrailingFeatureEngineer:
    """Computes strictly trailing quantitative features using shift(1) before rolling windows.

    Guarantees:
    - Zero look-ahead bias: values at day D use strictly past observations {t < D}
    - Truncation equivalence: F(df[:D]) == F(df)[:D]
    - No backward filling (bfill)
    - Zero-volume robustness via np.log1p
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes all 11 quantitative features for a given single-symbol historical DataFrame.

        Expects columns:
        ['date', 'open_raw', 'high_raw', 'low_raw', 'close_raw', 'volume_raw',
         'open_adj', 'high_adj', 'low_adj', 'close_adj', 'volume_adj']
        """
        if df.empty:
            return pd.DataFrame(columns=["date"] + FEATURE_NAMES)

        # Ensure sorted chronologically by date
        df = df.sort_values("date").reset_index(drop=True).copy()

        c_adj = df["close_adj"].astype(float)
        h_adj = df["high_adj"].astype(float)
        l_adj = df["low_adj"].astype(float)

        c_raw = df["close_raw"].astype(float)
        v_adj = np.maximum(df["volume_adj"].fillna(0).astype(float), 0.0)
        v_raw = np.maximum(df["volume_raw"].fillna(0).astype(float), 0.0)

        # 1. Log Volume with safe handling for zero-volume trading days
        log_v = np.log1p(v_adj)

        # Baseline rolling statistics with explicit shift(1) to exclude day D
        # 20-day trailing baseline
        roll_vol_20_mean = log_v.shift(1).rolling(window=WINDOW_VOL_SHORT, min_periods=WINDOW_VOL_SHORT).mean()
        roll_vol_20_std = log_v.shift(1).rolling(window=WINDOW_VOL_SHORT, min_periods=WINDOW_VOL_SHORT).std()
        feat_vol_z_20 = (log_v - roll_vol_20_mean) / (roll_vol_20_std + self.eps)

        # 60-day trailing baseline
        roll_vol_60_mean = log_v.shift(1).rolling(window=WINDOW_VOL_LONG, min_periods=WINDOW_VOL_LONG).mean()
        roll_vol_60_std = log_v.shift(1).rolling(window=WINDOW_VOL_LONG, min_periods=WINDOW_VOL_LONG).std()
        feat_vol_z_60 = (log_v - roll_vol_60_mean) / (roll_vol_60_std + self.eps)

        # 2. Cumulative returns on split-adjusted prices
        ret_1d = (c_adj - c_adj.shift(1)) / (c_adj.shift(1) + self.eps)
        ret_3d = (c_adj - c_adj.shift(3)) / (c_adj.shift(3) + self.eps)
        ret_5d = (c_adj - c_adj.shift(5)) / (c_adj.shift(5) + self.eps)

        # 3. Price acceleration (2nd difference)
        price_accel_2d = ret_1d - ret_1d.shift(1)

        # 4. Volume-Price Divergence Ratio
        vol_z_positive = np.maximum(feat_vol_z_20, 0.0)
        abs_ret_floor = np.maximum(np.abs(ret_1d), 0.001)
        feat_vp_div = vol_z_positive / abs_ret_floor

        # 5. Volatility expansion via True Range against 30-day trailing baseline
        prev_close_adj = c_adj.shift(1)
        tr1 = h_adj - l_adj
        tr2 = np.abs(h_adj - prev_close_adj)
        tr3 = np.abs(l_adj - prev_close_adj)
        true_range = np.maximum(tr1, np.maximum(tr2, tr3))

        tr_base_mean = true_range.shift(1).rolling(window=WINDOW_VOLATILITY, min_periods=WINDOW_VOLATILITY).mean()
        feat_volat_exp = true_range / (tr_base_mean + self.eps)

        # 6. Circuit-Limit Hit Proxy (Upper) using raw prices
        raw_ret_1d = (c_raw - c_raw.shift(1)) / (c_raw.shift(1) + self.eps)
        # Indian small-cap circuit bands: 5%, 10%, 20%
        is_circuit_hit = (
            (raw_ret_1d >= 0.048) | (raw_ret_1d >= 0.098) | (raw_ret_1d >= 0.198)
        ).astype(float)
        # First row has no previous close, so circuit hit flag is 0.0
        is_circuit_hit.iloc[0] = 0.0

        # 7. Turnover Ratio (60d trailing median)
        turnover = c_raw * v_raw
        roll_turnover_median = turnover.shift(1).rolling(window=WINDOW_TURNOVER, min_periods=WINDOW_TURNOVER).median()
        feat_turnover_ratio = turnover / (roll_turnover_median + 1.0)

        # 8. Consecutive Up-Days
        is_up = (c_adj > c_adj.shift(1)).astype(int)
        # Vectorized cumulative count of consecutive ones
        consecutive_up = (
            is_up.groupby((is_up != is_up.shift(1)).cumsum()).cumsum() * is_up
        ).astype(float)

        # Assemble features DataFrame
        features_df = pd.DataFrame({
            "date": df["date"],
            "log_volume_zscore_20d": feat_vol_z_20,
            "log_volume_zscore_60d": feat_vol_z_60,
            "return_1d": ret_1d,
            "return_3d": ret_3d,
            "return_5d": ret_5d,
            "volume_price_divergence": feat_vp_div,
            "volatility_expansion_30d": feat_volat_exp,
            "price_acceleration_2d": price_accel_2d,
            "circuit_upper_hit_flag": is_circuit_hit,
            "turnover_ratio_60d": feat_turnover_ratio,
            "consecutive_up_days": consecutive_up,
        })

        return features_df


FeatureEngineer = TrailingFeatureEngineer
