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
- **Surveillance Outcomes & Metrics (Original Saturated Run)**:
  - **Eligible Positives Scored**: 2 (`SEBI-DOL-2019`, `SEBI-UML-2021`).
  - **Peak Anomaly Scores**:
    - `SEBI-DOL-2019` (`DARSHANORNA.BO`): Peak score = **98.22%** (Raw score 0.1712 vs 99th pct baseline 0.1332).
    - `SEBI-UML-2021` (`UNISON.BO`): Peak score = **88.68%**.
  - **Recall**: 0.00% under saturated 100.0 threshold (95% Wilson CI: [0.00%, 65.76%]).
  - **Precision**: 0.00% (95% Wilson CI: [0.00%, 65.76%]).
  - **Fault Identified**: Threshold saturation at 100.0 due to small-denominator early expanding windows ($k < 100$). Addressed under ADR-010.

---

### EXP-004: ADR-010 Retrospective Benchmark Restatement
- **Date**: 2026-10-13 (Phase 4 Restatement)
- **Governance**: ADR-010 (Pre-specified mathematical distribution criteria)
- **Config Hash**: `01768157d4d2`
- **Configuration**:
  - `min_history_bars`: 60 sessions
  - `burn_in_bars`: 100 sessions (Excluded from percentile rank calibration pool)
  - `embargo_days`: 21 sessions (Constant training embargo)
  - `target_alert_rate`: 0.01 (1.0% alert-rate budget)
  - `multi_matter_excisions`: `DARSHANORNA.BO` (`2018-12-01` to `2019-02-15` & `2021-09-01` to `2022-06-30`); `UNISON.BO` (`2021-11-20` to `2022-01-15`)
  - `illiquid_control_rule`: Pre-window zero-volume share $\ge 60\%$ (matches Darshan Orna's 63.3%), using distinct peer symbols (`CTRL_ILLIQUID_PEER_01.BO`)
- **Calibration Distribution Properties**:
  - Calibration Stock-Days: 2,046 normal trading days (100-bar burn-in excluded).
  - Calibrated Threshold: **97.30** (Target alert budget: 1.0%; empirical alert rate: 1.03% / 10.3 flagged days per 1,000 normal days).
- **Benchmark Outcomes (Development Cases)**:
  - **Case-Level Recall**: **50.00%** (1/2 development cases detected; 95% Wilson CI: [9.45%, 90.55%]).
    - `SEBI-DOL-2019` (`DARSHANORNA.BO`): Peak score = **98.22%**, detected on 2019-01-07.
    - `SEBI-UML-2021` (`UNISON.BO`): Peak score = **88.68%**, not detected (below 97.30 threshold).
  - **Episode-Level Precision**: **9.09%** (1/11 alert episodes; 95% Wilson CI: [1.62%, 37.74%]).
    - Merged contiguous flagged days ($\le 3$ calendar day gap) into discrete alert episodes.
  - **Day-Level False Positive Rate**: **19.57** flagged days per 1,000 control stock-days (11/562 control days; 95% Wilson CI: [11.00, 34.70]).
  - **Exploratory Post-Hoc Analysis**: At a relaxed 5% budget (95th percentile, threshold 92.48%), recall remains 50.0% (1/2). Labeled explicitly as exploratory.
- **Surveillance Timing Analysis (Darshan Orna 2019)**:
  - First alert: `2019-01-07`.
  - Relative to `window_start` (`2019-01-07`): **0 days** (concurrent alert).
  - Relative to `precursor_start` (`2018-12-12`): **+26 days**.
  - **Limitation**: Price rose from ~₹60 to ₹100.5 prior to 2019-01-07 without triggering an alert. Model caught the scheme concurrently upon the volume surge (582,053 shares traded after 38 dormant zero-volume sessions), but provided zero advance warning during low-volume accumulation.
- **Embargo Wiring Proof ($E=21$ vs $E=0$)**:
  - Primary training cutoff: $t - 21$ bars. Sensitivity training cutoff: $t - 0$ bars.
  - 99.97% of evaluated bars exhibited raw decision score deltas ($|\Delta \text{raw}| > 0$).
  - Mean raw score delta: $0.011443$; Max raw score delta: $0.150601$.
- **Governance Designation**:
  - `SEBI-DOL-2019` and `SEBI-UML-2021` permanently designated as **development cases** (`split = dev`).
  - All subsequent candidate cases (Sadhna Broadcast, Superior Finlease, Svarnim Trade Udyog) form the **held-out test set** (`split = test`) and are gated behind the Price-Reconciliation Gate.


