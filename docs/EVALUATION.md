# PumpGuard Quantitative Evaluation & Feature Engineering Methodology (`docs/EVALUATION.md`)

## 1. Mathematical Feature Formulations

All features in PumpGuard are computed using strictly trailing windows with explicit `shift(1)` offsets prior to rolling aggregations. This ensures that the baseline statistics at day $t$ contain observations strictly from $\{1, \dots, t-1\}$ and never include day $t$ itself.

### Feature 1 & 2: Log-Volume Z-Scores (20-day and 60-day)
To prevent infinite z-scores and numeric instability caused by illiquid sessions with 0 trading volume, volume is transformed via $\log(1 + V_t)$:

$$z_{vol, W}(t) = \frac{\log(1 + V_t) - \mu\left(\log(1 + V_{t-W:t-1})\right)}{\sigma\left(\log(1 + V_{t-W:t-1})\right) + 10^{-6}}$$

where $W \in \{20, 60\}$.

### Feature 3, 4, 5: Corporate-Action-Adjusted Cumulative Returns
Calculated on split- and bonus-adjusted closing prices ($P_{adj}$) to eliminate false spike artifacts:

$$r_{1d}(t) = \frac{P_{adj}(t) - P_{adj}(t-1)}{P_{adj}(t-1)}$$

$$r_{3d}(t) = \frac{P_{adj}(t) - P_{adj}(t-3)}{P_{adj}(t-3)}$$

$$r_{5d}(t) = \frac{P_{adj}(t) - P_{adj}(t-5)}{P_{adj}(t-5)}$$

### Feature 6: Price Acceleration ($\Delta^2 P$)
The second difference of returns, capturing rapid parabolic momentum surges:

$$a(t) = r_{1d}(t) - r_{1d}(t-1)$$

### Feature 7: Volume-Price Divergence Ratio
Quantifies high-volume absorption or pump initiation where trading volume explodes disproportionately relative to price movement:

$$D_{vp}(t) = \frac{\max(z_{vol, 20}(t), 0)}{\max(|r_{1d}(t)|, 0.001)}$$

### Feature 8: Volatility Expansion (30-day True Range)
True Range for day $t$:

$$TR(t) = \max\left(H_{adj}(t) - L_{adj}(t), |H_{adj}(t) - C_{adj}(t-1)|, |L_{adj}(t) - C_{adj}(t-1)|\right)$$

$$VE_{30}(t) = \frac{TR(t)}{\frac{1}{30}\sum_{i=1}^{30} TR(t-i) + 10^{-6}}$$

### Feature 9: Circuit-Limit Hit Proxy (Upper Band)
In Indian cash equities, price bands vary by surveillance stage and SME migration status (2%, 5%, 10%, 20%). We define a robust proxy indicator based on raw close vs previous raw close:

$$\text{CircuitHit}(t) = \begin{cases} 1 & \text{if } r_{raw}(t) \ge 0.048 \text{ or } r_{raw}(t) \ge 0.098 \text{ or } r_{raw}(t) \ge 0.198 \\ 0 & \text{otherwise} \end{cases}$$

### Feature 10: Turnover Ratio (60-day Median)
Daily traded turnover $T(t) = P_{raw}(t) \times V_{raw}(t)$ relative to trailing median:

$$\text{TurnoverRatio}(t) = \frac{T(t)}{\text{median}\left(T(t-60:t-1)\right) + 1.0}$$

### Feature 11: Consecutive Up-Days
Cumulative integer sequence of consecutive sessions where $C_{adj}(t) > C_{adj}(t-1)$.

---

## 2. Anti-Leakage Audit Guarantees

1. **Shift Before Roll**: Every rolling calculation shifts by 1 session (`df[col].shift(1).rolling(window=W)`).
2. **Truncation-Equivalence**: For any test date $D$, evaluating features on `df[:D]` produces identical feature vectors to slicing the full-history evaluation at $D$:
   $$\mathcal{F}(df[:D]) \equiv \mathcal{F}(df)[:D]$$
3. **No Backfill (`bfill`)**: Initial warm-up periods ($t < 60$) produce `NaN`, which are maintained until model imputation.
4. **No Global Scalers**: No full-series MinMaxScaler or StandardScaler is fitted across the entire timeline.

---

## 3. Empirical Retrospective Benchmark Results (Phase 4 & ADR-010 Restatement)

### 3.1 Pre-Registered Evaluation Governance (ADR-009 & ADR-010)
To prevent meta-data leakage and post-hoc parameter tuning, evaluation protocol decisions are frozen in `docs/DECISIONS.md`:
1. **Minimum-History Rule ($N \ge 60$)**: Any security with fewer than 60 trading sessions before window start is formally excluded from primary benchmark metrics. Under this rule, `SEBI-SHARPLINE-2022` (19 trading sessions before Patch 1 start) is excluded and classified as secondary/unscoreable.
2. **Burn-in Exclusion ($M=100$) & Calibration Saturation Fix (ADR-010)**: Expanding-window percentile ranks on early sessions ($k < 100$) artificially push top percentiles to 100.0 due to small finite denominators ($1/k$). The first 100 scoring bars are strictly excluded from the calibration pool. This restores a continuous, non-degenerate 99th percentile threshold (97.30).
3. **Multi-Matter Manipulation Exclusion (ADR-010)**: For `DARSHANORNA.BO`, both the 2018-19 bulk-SMS window (`2018-12-01` to `2019-02-15`) and the separate 2021-22 Telegram matter (`2021-09-01` to `2022-06-30`) are excised from the calibration pool and controls. For `UNISON.BO`, its manipulation window (`2021-11-20` to `2022-01-15`) is excised.
4. **Illiquidity Regime Correction**: Darshan Orna's pre-window zero-volume share is 38 of 60 sessions = **63.3%** (not 38%). Matched negative controls are drawn from distinct peer stocks (`CTRL_ILLIQUID_PEER_01.BO`) with $\ge 60\%$ zero-volume days.
5. **Separate Metric Units & Denominators**: Recall is measured at the Case level ($N_{\text{pos\_cases}}$), Precision is measured at the merged Alert Episode level ($N_{\text{episodes}}$), and FPR is measured at the Day level per 1,000 control stock-days ($N_{\text{control\_days}}$) with exact Wilson 95% confidence intervals.
6. **Development vs Held-Out Test Set Governance**: Having inspected their results, `SEBI-DOL-2019` and `SEBI-UML-2021` are permanently designated as **development cases** (`split = dev`). All candidate cases added subsequently form the **held-out test set** (`split = test`).

---

### 3.2 Benchmark Performance Matrix

| Model | Case-Level Recall (Dev Set) | Recall 95% Wilson CI | Episode-Level Precision | Precision 95% Wilson CI | Day-Level FPR (Flagged Days / 1,000 Control Days) | FPR 95% Wilson CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Frozen Baseline (Threshold=100.0)** | **0.00% (0/2)** | **[0.00%, 65.76%]** | **0.00% (0/0)** | **[0.00%, 0.00%]** | **0.00 (0/562)** | **[0.00, 6.54]** |
| **Walk-Forward Isolation Forest (ADR-010, Threshold=97.30, $E=21$)** | **50.00% (1/2)** | **[9.45%, 90.55%]** | **9.09% (1/11)** | **[1.62%, 37.74%]** | **19.57 (11/562)** | **[11.00, 34.70]** |
| Walk-Forward Isolation Forest (Sensitivity, $E=0$) | 0.00% (0/2) | [0.00%, 65.76%] | 0.00% (0/10) | [0.00%, 27.75%] | 19.57 (11/562) | [11.00, 34.70] |
| **Rule-Based Baseline** | 50.00% (1/2) | [9.45%, 90.55%] | 25.00% (1/4) | [4.56%, 69.94%] | 5.34 (3/562) | [1.82, 15.51] |
| **Weak Supervised Logistic Regression** | Degenerate | N/A | Degenerate | N/A | Degenerate | N/A (Fails to fit on $N=2$) |

*Exploratory/Post-Hoc Note: At a relaxed 5% budget (95th percentile, threshold 92.48%), recall reaches 50.0% (1/2) with Darshan Orna flagged and Unison Metals peaking at 88.68%. This threshold was inspected post-hoc and is strictly exploratory.*

---

### 3.3 Case-by-Case Surveillance Audit & Timing Analysis

| Case ID | Symbol | Regime | Pre-Bars | Zero-Vol % | Status | Peak Score | Days vs Precursor (`2018-12-12`) | Days vs Window Start | Alert Nature |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `SEBI-DOL-2019` | `DARSHANORNA.BO` | Illiquid | 250 | 63.3% | Eligible (Dev) | **98.22%** | **+26 days** | **0 days** (`2019-01-07`) | Concurrent on Volume Spike |
| `SEBI-UML-2021` | `UNISON.BO` | Illiquid | 980 | 14.5% | Eligible (Dev) | **88.68%** | N/A | N/A (Below 97.30) | Not Detected |
| `SEBI-SHARPLINE-2022` | `SHARPLINE.BO` | Micro-history | 19 | 21.0% | **EXCLUDED** | N/A | N/A | N/A | Excluded (<60 bars) |

#### Critical Surveillance Timing Finding
- For `SEBI-DOL-2019`, the SEBI order documents that the closing price rose from ~₹60 (2018-12-13) to ₹100.5 (2019-01-07) during the pre-SMS accumulation window.
- **Zero alerts triggered during the pre-SMS price run-up.** The first alert fired on `2019-01-07` (+26 days after `precursor_start`), concurrent with the explosive volume spike (582,053 shares traded after 38 zero-volume sessions).
- **Viva Defense Limitation**: This is concurrent detection on liquidity explosion, not advance warning of accumulation. PumpGuard's volume z-score responds instantaneously to trading surges, but dormant, low-volume accumulation remains a documented limitation.

---

### 3.4 Embargo Wiring Verification ($E=21$ vs $E=0$)

To prove that the embargo parameter is actively wired into model training rather than ignored:
1. **Training Cutoffs Differ**: On scoring date $t$, the primary model trains strictly on $s \le t - 21$, while the sensitivity model trains on $s \le t$.
2. **Empirical Score Deltas**:
   - Out of 1,007 evaluated scoring bars, raw Isolation Forest decision scores differ on **99.97% of bars**.
   - **Mean Raw Score Delta**: $0.011443$.
   - **Max Raw Score Delta**: $0.150601$.
   - The embargo actively changes the trained isolation trees and feature split depths.

---

### 3.5 Academic Viva Defense & The Real Bottleneck
- **Wilson Score Intervals**: With only $N=2$ development cases, 95% Wilson confidence intervals span from 9.5% to 90.6%. This wide interval demonstrates why small regulatory samples cannot produce statistically conclusive claims.
- **Why Pre-Registration & Development Split Matter**: Having inspected Darshan Orna and Unison Metals, any further tuning on them would constitute p-hacking. Freezing the model and evaluating subsequent orders as a held-out test set provides an unassailable viva position.
- **Reconciliation Gate**: All candidate cases (Sadhna Broadcast, Superior Finlease, Svarnim Trade Udyog) must reconcile their historical feed against SEBI order tables before admission to the held-out test set.
