# PumpGuard Quantitative Surveillance Experiment Log (`docs/EXPERIMENTS.md`)

This log provides an immutable record of all anomaly detector training, calibration, and backtest runs. All configurations, baseline comparisons, and hyperparameter selections are documented here prior to evaluation to defend against post-hoc parameter tuning on enforcement cases.

---

## Log Protocol
- Every entry records: Run ID, Model Version, Refit Strategy, Calibration Dataset, Evaluation Metric, and Outcome.
- Failures, degenerate scores, and sub-optimal baselines are preserved to demonstrate scientific transparency.

---

## Experiment Registry

### EXP-001: Baseline Feature Engineering & Truncation Equivalence
- **Date**: 2026-10-13
- **Commit**: `7d316ab` (Pre-registration of ADR-008 frozen feature definitions)
- **Objective**: Verify that 11 trailing features computed with `shift(1)` produce zero look-ahead bias across 100+ consecutive trading sessions.
- **Config**:
  - `WINDOW_VOL_SHORT`: 20 days
  - `WINDOW_VOL_LONG`: 60 days
  - `WINDOW_TURNOVER`: 60 days
  - `WINDOW_VOLATILITY`: 30 days
  - `EPSILON`: $10^{-6}$
- **Outcome**: Passed. Truncation equivalence proven for every date $D \in [65, 150]$ across multiple symbols. Price and volume reconciliation verified against SEBI Order Table 24 for Darshan Orna (`DARSHANORNA.BO`) and Unison Metals (`UNISON.BO`).

### EXP-002: Walk-Forward Isolation Forest Architecture (Planned Phase 3)
- **Date**: 2026-10-13 (Phase 3)
- **Model**: `IsolationForest(n_estimators=100, max_samples=0.8, contamination='auto', random_state=42)`
- **Refit Strategy**: Monthly fixed calendar refit (every 21 trading sessions) independent of case dates.
- **Score Normalization**: Trailing percentile rank: $\text{Rank}(s_t) = \frac{\sum_{i=1}^{t-1} \mathbb{I}(s_i \le s_t)}{t-1} \times 100$.
- **Threshold Calibration**: Label-free alert budget set to top 1.0% (99th percentile) on non-case historical series.
- **Baselines**:
  - Baseline 1: Rule-based composite Z-score ($\mathbb{I}(z_{vol,20} > 3.0 \land r_{1d} > 0.04)$)
  - Baseline 2: Weak regularized Logistic Regression ($L_2$ penalty, $C=0.01$) evaluated via Grouped Leave-One-Case-Out CV.
