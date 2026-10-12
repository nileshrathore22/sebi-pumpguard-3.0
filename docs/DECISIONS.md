# PumpGuard Architecture & Design Decisions Record (ADR)

This document records the architectural, statistical, and engineering decisions made in PumpGuard. Every decision is documented to be rigorously defensible during academic viva examination.

---

## ADR-001: Walk-Forward Model Training with Embargo Gap
- **Context**: Anomaly detection models trained on a complete historical time series that encompasses the manipulation period suffer from model-fitting leakage (the model learns the anomaly as part of normal distribution).
- **Decision**:
  - We use a **walk-forward training scheme**: To score date $D$, the Isolation Forest is fit solely on historical data strictly before $D$.
  - To prevent computational explosion while preserving strict causality, models are refit periodically (monthly) rather than daily.
  - Normalization statistics (mean, std, median) are strictly trailing (`closed='left'`).
  - An embargo gap is enforced before known case windows to avoid contamination from initial covert accumulation phases.
- **Viva Defense**: Demonstrates understanding that time-series ML cannot use random k-fold or full-history unsupervised fits without leakage.

---

## ADR-002: Truncation-Equivalence as the Primary Leakage Guard
- **Context**: Off-by-one errors in rolling windows, look-ahead indexing in pandas (`shift(-1)`), or centered windows create catastrophic silent data leaks.
- **Decision**:
  - We establish an automated property-based test: For any random date $D$, computing features on `df[:D]` must be bit-for-bit identical to slicing the features computed on the full `df` at date $D$.
  - Rolling windows enforce `closed='left'` so that day $D$'s spike does not dilute its own baseline.
- **Viva Defense**: Provides mathematical proof of zero look-ahead bias rather than relying on code inspection.

---

## ADR-003: Grouped Leave-One-Case-Out Cross-Validation & Wilson Intervals
- **Context**: The verified SEBI benchmark contains 15–20 enforcement cases. A fixed 50/50 train/test split yields $\sim 8$ cases per fold, producing extreme variance and risking data leakage if cases from the same enforcement order appear in both splits.
- **Decision**:
  - We employ **Grouped Leave-One-Case-Out Cross-Validation (GLOO-CV)**, grouping cases by SEBI Order Reference or Symbol.
  - Threshold calibration is performed strictly on the training folds.
  - Due to the small sample size ($n \approx 15\text{--}20$), bootstrap confidence intervals have erratic coverage; we calculate **Wilson score intervals** for precision and recall.
- **Viva Defense**: Statistically honest methodology acknowledging the exact constraints of empirical regulatory enforcement data.

---

## ADR-004: Quantifying FPR as Flagged Days per 1,000 Stock-Days
- **Context**: In financial surveillance, standard ROC False Positive Rates (FPR = FP / (FP + TN)) are misleading because legitimate trading days vastly outnumber manipulation days ($>99.5\%$ negative class), making FPR appear artificially near-zero.
- **Decision**:
  - We report **Flagged Days per 1,000 Stock-Days** on verified negative control periods (matched by sector and market capitalization).
  - We simultaneously report the **Daily Alert Rate** to represent real-world analyst workflow burden.
- **Viva Defense**: Follows quantitative surveillance industry standards (similar to SEBI IMAS and FINRA radar systems).

---

## ADR-005: Precomputed Score Serving & Endpoint Rate Limiting
- **Context**: Computing multi-feature trailing metrics and fitting Isolation Forests inside an online HTTP request handler violates production latency requirements and invites denial-of-service vulnerabilities.
- **Decision**:
  - `GET /stocks/{symbol}/score` strictly reads precomputed rows from the `anomaly_scores` table populated by scheduled worker runs.
  - `POST /evaluate/backtest` is protected with admin authentication and rate limiting.
- **Viva Defense**: Clean separation between offline compute / batch scoring and online low-latency serving.

---

## ADR-006: Deterministic Grounding & SQL Case Citations over Vector Store
- **Context**: LLMs generate plausible-sounding but hallucinated statistics and may use legally perilous accusations ("guaranteed fraud", "market manipulation"). Vector databases for 15–20 structured cases introduce unnecessary infrastructure and non-determinism.
- **Decision**:
  - Grounding is deterministic: every number and date in generated prose must strictly match the precomputed feature snapshot JSON.
  - A banned-term list prevents legally defamatory language; descriptions must strictly characterize statistical deviation from baseline.
  - When the LLM fails grounding or no API key is provided, the system falls back seamlessly to a deterministic template generator.
  - Case citations query `sebi_cases` directly via relational SQL.
- **Viva Defense**: Ensures 100% testable, hallucination-free output suitable for regulatory and academic review.

---

## ADR-007: Fallback Data Source & Indian Equity Realism
- **Context**: Small/micro-cap stocks frequently suffer from missing data, trading halts, upper circuit freezes, or splits/bonuses on free APIs like yfinance.
- **Decision**:
  - We include an NSE Bhavcopy archive parser fallback with a data-availability health report.
  - Price momentum is computed on split/bonus-adjusted prices.
  - We implement a minimum-liquidity filter and log-transformed volume to prevent division-by-zero or infinite z-scores on illiquid trading sessions.
  - We explicitly track upper/lower circuit-limit freezes as first-class domain features.
- **Viva Defense**: Direct domain adaptation for the realities of Indian equity market microstructure.

---

## ADR-008: Frozen Trailing Feature Formulations & Anti-Leakage Design (Pre-Specified 2026-10-13)
- **Context**: Tuning feature definitions or window parameters after inspecting SEBI enforcement case dates constitutes *meta-data leakage* (overfitting surveillance heuristics to known historical investigations).
- **Decision**:
  - We freeze the following 11 strictly trailing features calculated using `shift(1)` before any rolling operations:
    1. **Log-Volume Z-Score (20d)**: $z_{vol,20} = \frac{\log(1 + V_t) - \mu(\log(1 + V_{t-20:t-1}))}{\sigma(\log(1 + V_{t-20:t-1})) + \epsilon}$
    2. **Log-Volume Z-Score (60d)**: $z_{vol,60} = \frac{\log(1 + V_t) - \mu(\log(1 + V_{t-60:t-1}))}{\sigma(\log(1 + V_{t-60:t-1})) + \epsilon}$
    3. **1-Day Split-Adjusted Return**: $r_{1d} = \frac{P_{adj, t} - P_{adj, t-1}}{P_{adj, t-1}}$
    4. **3-Day Cumulative Return**: $r_{3d} = \frac{P_{adj, t} - P_{adj, t-3}}{P_{adj, t-3}}$
    5. **5-Day Cumulative Return**: $r_{5d} = \frac{P_{adj, t} - P_{adj, t-5}}{P_{adj, t-5}}$
    6. **Price Acceleration (2nd Difference)**: $a_t = r_{1d, t} - r_{1d, t-1}$
    7. **Volume-Price Divergence Ratio**: $D_{vp} = \frac{\max(z_{vol,20}, 0)}{\max(|r_{1d}|, 0.001)}$
    8. **Volatility Expansion (30d)**: Ratio of current true range to 30-day trailing mean true range: $VE_{30} = \frac{TR_t}{\mu(TR_{t-30:t-1}) + \epsilon}$ where $TR_t = \max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|)$.
    9. **Circuit-Limit Proxy (Upper)**: Binary flag if raw daily return is near standard Indian circuit bands: $\mathbb{I}(r_{raw, t} \ge 0.048 \text{ or } r_{raw, t} \ge 0.098 \text{ or } r_{raw, t} \ge 0.198)$.
    10. **Turnover Ratio (60d)**: Turnover $T_t = P_t \times V_t$ relative to trailing 60-day median: $\frac{T_t}{\text{median}(T_{t-60:t-1}) + \epsilon}$.
    11. **Consecutive Up-Days**: Running count of consecutive sessions where $C_t > C_{t-1}$.
  - Warm-up periods remain `NaN` and are never backfilled (`bfill`).
  - No global or full-series scalers; all normalizations are strictly trailing.
- **Viva Defense**: Pre-registration of quantitative metrics eliminates researcher degrees of freedom and guarantees defensibility.

---

## ADR-009: Pre-Evaluation Benchmark Protocol & Statistical Governance (Frozen 2026-10-13)
- **Context**: Evaluating ML models on a small set of historical enforcement cases with differing liquidity profiles, listing ages, and missing data risks serious selection bias and misleading detection rates.
- **Decisions Frozen Before Scoring Any Cases**:
  1. **Liquidity Policy & Matched Illiquid Controls (Darshan Orna 2019)**:
     - In `SEBI-DOL-2019`, 38 of 60 pre-window sessions had zero volume. This reflects an illiquid regime rather than pure accumulation. After a silent stretch, any incoming trade appears as an extreme volume surge.
     - Policy chosen: **Retain as an explicit "illiquid-regime" case**.
     - Statistical control constraint: Matched negative controls for this case **must include equally illiquid stocks** ($\ge 30\%$ zero-volume sessions in their pre-window baseline). Reporting high detection on `DOL-2019` without demonstrating low false alarms on illiquid controls is invalid.
  2. **Minimum-History Rule**:
     - Rule: **No stock-day may be scored unless the security has at least $N = 60$ valid historical trading sessions prior to the scoring date**.
     - Application: `SEBI-SHARPLINE-2022` listed on 2021-09-07 but first traded on 2022-03-15 (averaging 115 shares/day prior). Patch 1 started on 2022-04-12, only ~20 sessions after initial trading.
     - Under $N = 60$, Patch 1 is completely unscoreable, and Patch 2 only partially scoreable.
     - Classification: `SEBI-SHARPLINE-2022` is formally **EXCLUDED from primary evaluation metrics** (or retained solely as an exploratory secondary case). The minimum-history threshold $N$ will strictly not be adjusted downward to force Sharpline to pass.
  3. **Global Fixed Data Start Date**:
     - All equities in the evaluation universe are fetched from a single global calendar date (`2018-01-01`), rather than relative offsets ("window start minus $K$ days").
     - Rationale: Relative offsets cause the monthly refit calendar to depend on the case window, leaking label timing into model training boundaries.
  4. **Constant Embargo Length & Sensitivity Analysis**:
     - The training embargo is fixed at a constant $E = 21$ trading sessions relative to each scoring date $D$ (training on $t \le D - 21$), independent of any case window.
     - A sensitivity run with no embargo ($E = 0$) is pre-registered and must be reported alongside $E = 21$.
  5. **Frozen Alert-Rate Budget & Calibration Set**:
     - The operational alert budget is frozen at **1.0% (99th percentile)**.
     - The threshold is calibrated label-free exclusively on pooled non-case historical series (`label == 'negative'` or historical periods outside any case), with **all known case windows strictly excluded** from calibration.
  6. **Synthetic Isolation**:
     - Synthetic test results (e.g. `SYNTH_` scoring $\ge 90$) verify software code correctness only.
     - Synthetic cases are strictly excluded from all reported precision, recall, lead time, and FPR benchmark tables.
  7. **Audit Logging**:
     - Every backtest execution must be recorded in `docs/EXPERIMENTS.md` with an SHA-256 hash of its configuration parameters, git commit, and execution timestamp.
- **Viva Defense**: Freezing statistical policies prior to case scoring prevents p-hacking, hindsight bias, and post-hoc rationalization.

---

## ADR-010: Calibration Pool Sanitization, Burn-In Exclusion, and Surveillance Metric Units (Pre-Specified 2026-10-13)
- **Context**: Phase 4 empirical calibration exposed a mathematical saturation artifact: expanding-window rank normalization in early sessions ($k < 100$) produces artificial clusters of 100.0 scores ($1/k$ running-maximum probability). Pooling these bars pushed the label-free 99th percentile cutoff to 100.0. Furthermore, multi-matter symbols (`DARSHANORNA.BO`) inadvertently retained their separate 2021-22 Telegram manipulation window in the non-case pool. Finally, reporting case-level precision caused metric unit conflation.
- **Decisions**:
  1. **Score Warm-Up Exclusion (Burn-in Period $M=100$)**:
     - The first $M = 100$ scoring bars of any series are treated as an empirical burn-in period for the trailing percentile distribution and are **strictly excluded from the calibration pool**.
     - Justified strictly by mathematical properties of expanding-window rank statistics, completely independent of case outcomes.
  2. **Multi-Matter Manipulation Exclusion**:
     - For any symbol involved in multiple regulatory proceedings (e.g. `DARSHANORNA.BO` in 2018-19 bulk-SMS and 2021-22 Telegram), **all known investigation windows and precursor periods across all matters are strictly excised** from the calibration pool and from negative controls (for Darshan Orna, `2018-12-01` to `2019-02-15` and `2021-09-01` to `2022-06-30`).
  3. **Illiquid Control Definition Correction**:
     - The matching rule is defined by the actual zero-volume fraction: Darshan Orna's pre-window zero-volume share is 38 of 60 sessions = **63.3%** (not 38%). Matched illiquid controls must possess $\ge 60\%$ zero-volume sessions in their pre-window baseline.
     - Controls must be distinct independent peer symbols (`CTRL_ILLIQUID_PEER_01.BO`), never sharing a ticker with a positive case.
  4. **Multi-Level Surveillance Metric Units & Denominators**:
     - **Recall (Case-Level)**: $\frac{\text{Detected Cases}}{\text{Total Positive Cases}}$ (Denominator: $N_{\text{pos\_cases}}$).
     - **Precision (Episode-Level)**: Contiguous or near-contiguous flagged days ($\le 3$ business days apart) are merged into discrete **Alert Episodes**. Precision is $\frac{\text{True Positive Episodes}}{\text{Total Alert Episodes}}$ (Denominator: $N_{\text{episodes}}$). Wilson 95% CIs are computed on episode counts.
     - **False Positive Rate (Day-Level Burden)**: Flagged control days per 1,000 control stock-days (Denominator: $N_{\text{control\_days}}$), with Wilson 95% CIs on the daily false alarm probability.
  5. **Price-Reconciliation Gate for Candidate Cases**:
     - Scrip codes and symbols for unverified candidate cases (`SADHNA`, `SUPERIOR`, `SVARNIM`) are marked `TO_CONFIRM`.
     - Every newly ingested case must pass an automated Price-Reconciliation Gate against numbers printed in the SEBI order before it can be marked `verified=true` or scored.
  6. **Permanent Split Designation**:
     - Having inspected their scoring outcomes, `SEBI-DOL-2019` and `SEBI-UML-2021` are permanently designated as **development cases** (`split = dev`).
     - All candidate cases added subsequently form the **held-out test set** (`split = test`) and will only be scored once the system architecture is frozen.
- **Viva Defense**: Fixing calibration saturation from distribution properties rather than tuning to cases preserves strict statistical integrity and defends against viva cross-examination.

