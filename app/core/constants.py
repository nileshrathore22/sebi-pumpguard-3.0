"""Core constants, regulatory disclaimers, and configuration parameters for PumpGuard."""

# Mandatory Legal & Academic Disclaimer
REGULATORY_DISCLAIMER = (
    "DISCLAIMER: PumpGuard provides quantitative anomaly risk scores for research and academic "
    "purposes only. Scores reflect statistical divergence from historical price-volume baselines "
    "and do NOT constitute an accusation of fraudulent conduct, market manipulation, or financial/investment advice."
)

# Anomaly Scoring Constants
SCORE_MIN = 0.0
SCORE_MAX = 100.0
DEFAULT_DEV_ANOMALY_THRESHOLD = 75.0

# Trailing Window Lengths (Trading Days)
WINDOW_VOL_SHORT = 20
WINDOW_VOL_LONG = 60
WINDOW_TURNOVER = 60
WINDOW_VOLATILITY = 30
WINDOW_CIRCUIT_BAND = 20

# Feature Names
FEATURE_NAMES = [
    "log_volume_zscore_20d",
    "log_volume_zscore_60d",
    "return_1d",
    "return_3d",
    "return_5d",
    "volume_price_divergence",
    "volatility_expansion_30d",
    "price_acceleration_2d",
    "circuit_upper_hit_flag",
    "turnover_ratio_60d",
    "consecutive_up_days",
]

# Grounding Check Constraints for LLM Explanation Layer
BANNED_EXPLANATION_TERMS = [
    "fraud",
    "scam",
    "guaranteed",
    "manipulation",
    "conspiracy",
    "illegal",
    "criminal",
    "cheat",
]

ALLOWED_EXPLANATION_CLAIMS = [
    "volume expansion",
    "price momentum",
    "turnover surge",
    "circuit freeze",
    "statistical divergence",
    "volatility expansion",
    "anomalous activity",
]

# Evaluation Constants
NEGATIVE_CONTROL_METRIC_UNIT = "per 1,000 stock-days"
