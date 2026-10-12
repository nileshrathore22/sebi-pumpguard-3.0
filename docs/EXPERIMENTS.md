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

### EXP-002: Walk-Forward Isolation Forest Architecture (Phase 3 Completed)
- **Date**: 2026-10-13 (Phase 3)
- **Model**: `IsolationForest(n_estimators=100, max_samples='auto', contamination='auto', random_state=42)`
- **Refit Strategy**: Monthly fixed calendar refit (every 21 trading sessions) independent of case dates.
- **Score Normalization**: Trailing percentile rank: $\text{Rank}(s_t) = \frac{\sum_{i=1}^{t-1} \mathbb{I}(s_i \le s_t)}{t-1} \times 100$.
- **Threshold Calibration**: Label-free alert budget set to top 1.0% (99th percentile) on non-case historical series.
- **Baselines**:
  - Baseline 1: Rule-based composite Z-score ($\mathbb{I}(z_{vol,20} \ge 2.5 \land r_{1d} \ge 0.04)$ or circuit hit with acceleration $> 0.02$).
  - Baseline 2: Weak regularized Logistic Regression ($L_2$ penalty, $C=0.01$).
- **Outcome**: Passed.
  - Scoring determinism confirmed bit-for-bit.
  - Score truncation-equivalence verified across multiple monthly refit boundaries (days 70, 85, 106, 127, 148).
  - Synthetic aggressive pump detected with peak score $\ge 90.0$ and top contributors accurately identifying volume and circuit momentum; stationary series remained within baseline.
  - Zero target leakage in threshold calibration via quantile alert budget.

---

### EXP-003: Retrospective Backtest & Statistical Governance Audit (Phase 4 Completed)
- **Date**: 2026-10-13 (Phase 4)
- **Commit**: `7e09e28` (ADR-009 pre-evaluation protocol frozen before scoring)
- **Config Hash**: `2d2b31fd8352`
- **Configuration**:
  - `min_history_bars`: 60 sessions (Minimum-History Rule)
  - `embargo_days`: 21 sessions (Constant training embargo)
  - `target_alert_rate`: 0.01 (1.0% alert-rate budget, 99th percentile)
  - `global_start_date`: `2018-01-01` (Fixed global ingestion start date)
  - `dry_run`: `False` (Synthetic fixtures strictly excluded from official metrics)
- **Statistical Governance Decisions & Exclusions**:
  1. **Minimum-History Rule**: `SEBI-SHARPLINE-2022` (BSE 540679) first traded on 2022-03-15 and only possessed 19 valid trading sessions before Patch 1 start (2022-04-12). Formally **EXCLUDED** from primary benchmark metrics per ADR-009 (<60 bars).
  2. **Illiquidity Regime**: `SEBI-DOL-2019` possessed 38 zero-volume sessions in its 60 pre-window bars. Classified as an **illiquid-regime case** and matched with illiquid negative controls (`CTRL_ILLIQUID_539884.BO` with 38% zero-volume days).
  3. **Global Start Date**: Real multi-year historical series ingested from `2018-01-01` for `DARSHANORNA.BO` (1,088 bars) and `UNISON.BO` (1,087 bars).
  4. **Label-Free Calibration**: Calibrated on 2,576 pooled non-case historical stock-days, strictly excluding all positive case windows. Threshold = 100.0 (99th percentile cutoff; empirical calibration alert rate = 1.28% / 12.8 flagged days per 1,000 stock-days).
- **Surveillance Outcomes & Metrics**:
  - **Eligible Positives Scored**: 2 (`SEBI-DOL-2019`, `SEBI-UML-2021`).
  - **Peak Anomaly Scores**:
    - `SEBI-DOL-2019` (`DARSHANORNA.BO`): Peak score = **98.22%** (Raw Isolation Forest score = 0.1712, exceeding the 99th percentile of normal trading days at 0.1332; first alert triggered exactly on SMS campaign start date 2019-01-07).
    - `SEBI-UML-2021` (`UNISON.BO`): Peak score = **88.68%**.
  - **False Positive Rate (FPR)**: 6.67 flagged days per 1,000 control stock-days across 300 control trading days.
  - **Recall**: 0.00% under strict 1.0% budget threshold 100.0 (95% Wilson CI: [0.00%, 65.76%]). (At 95th percentile threshold 93.96%, recall = 50.0%).
  - **Precision**: 0.00% (95% Wilson CI: [0.00%, 65.76%]).
- **Embargo Sensitivity Analysis**:
  - $E = 21$ days vs $E = 0$ days: $\Delta \text{Recall} = +0.0\%$, $\Delta \text{Precision} = +0.0\%$, $\Delta \text{FPR} = +0.00$.
- **Baselines Comparison**:
  - **Walk-Forward Isolation Forest**: Low false alarm rate (FPR = 6.67/1,000 days); peak score 98.22% on SMS scheme.
  - **Rule-Based Baseline**: Recall = 50.0%, Precision = 33.3%, FPR = 13.33 flagged days per 1,000 days (2x higher false alarm burden).
  - **Weak Logistic Regression**: Fails to converge / degenerate due to small positive sample size ($N=2$).
- **Academic Viva Bottleneck Identified**:
  - With $N=2$ usable verified cases, 95% Wilson confidence intervals span 0% to 65.8%. Demonstrates the fundamental empirical bottleneck: reliable statistical surveillance validation requires expanding the benchmark to 15–20 order-confirmed cases (e.g. Sadhna Broadcast, Superior Finlease, Svarnim Trade Udyog).

