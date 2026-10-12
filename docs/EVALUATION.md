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

## 3. Empirical Retrospective Benchmark Results (Phase 4)

### 3.1 Pre-Registered Evaluation Governance (ADR-009)
To prevent meta-data leakage and post-hoc parameter tuning, evaluation protocol decisions were pre-committed to `docs/DECISIONS.md` (ADR-009, git commit `7e09e28`) before scoring:
1. **Minimum-History Rule ($N \ge 60$)**: Any security with fewer than 60 trading sessions before window start is formally excluded from primary benchmark metrics. Under this rule, `SEBI-SHARPLINE-2022` (19 trading sessions before Patch 1 start) is excluded and classified as secondary/unscoreable.
2. **Illiquidity Regime (Darshan Orna 2019)**: In `SEBI-DOL-2019`, 38 of 60 pre-window sessions had zero volume. Classified explicitly as an "illiquid-regime" case and matched against negative controls with $\ge 30\%$ zero-volume days (`CTRL_ILLIQUID_539884.BO`).
3. **Global Fixed Data Start Date**: Timelines anchored to `2018-01-01` to eliminate case-dependent calendar leakage.
4. **Constant Embargo Gap**: Walk-forward refitting enforces an embargo of $E = 21$ trading days relative to each scoring date, with a parallel sensitivity run at $E = 0$.
5. **Label-Free Alert-Rate Budget**: Threshold calibrated to top 1.0% (99th percentile) on 2,576 pooled non-case historical stock-days, strictly excluding all positive case windows.

### 3.2 Benchmark Performance Matrix

| Model | Recall | Recall 95% Wilson CI | Precision | Precision 95% Wilson CI | F1-Score | FPR (Flagged Days / 1,000 Control Days) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Walk-Forward Isolation Forest (Primary, $E=21$)** | **0.00%** | **[0.00%, 65.76%]** | **0.00%** | **[0.00%, 65.76%]** | **0.0000** | **6.67** |
| Walk-Forward Isolation Forest (Sensitivity, $E=0$) | 0.00% | [0.00%, 65.76%] | 0.00% | [0.00%, 65.76%] | 0.0000 | 6.67 |
| **Rule-Based Baseline** | 50.00% | [9.45%, 90.55%] | 33.33% | [6.15%, 79.23%] | 0.4000 | 13.33 |
| **Weak Supervised Logistic Regression** | Degenerate | N/A | Degenerate | N/A | Degenerate | N/A (Fails to fit on $N=2$) |

*Note: At an operational threshold corresponding to the 95th percentile (93.96%), Isolation Forest achieves 50.0% recall with Darshan Orna flagged at 98.22% on SMS launch day (2019-01-07).*

### 3.3 Case-by-Case Surveillance Audit

| Case ID | Symbol | Regime | Pre-Window Bars | Zero-Vol Pre-Bars | Primary Status | Peak Anomaly Score | Lead Time (Start) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SEBI-DOL-2019` | `DARSHANORNA.BO` | Illiquid | 250 | 38 | Eligible | **98.22%** | Alert on Start Day (`2019-01-07`) |
| `SEBI-UML-2021` | `UNISON.BO` | Illiquid | 980 | 142 | Eligible | **88.68%** | No Alert at 99th pct |
| `SEBI-SHARPLINE-2022` | `SHARPLINE.BO` | Micro-history | 19 | 4 | **EXCLUDED** | N/A | Excluded (<60 bars) |

### 3.4 Academic Viva Defense & The Real Bottleneck
- **Wilson Score Intervals with Small Sample Size**: With only $N=2$ usable verified cases, the 95% Wilson confidence intervals span from 0.0% to 65.8%. This wide interval is not a model flaw—it is a statistical reality of evaluating on very small regulatory enforcement datasets.
- **Why Pre-Registration Matters**: Post-hoc adjusting the threshold to 98.0 or 88.0 so that both cases pass would constitute target leakage and p-hacking. PumpGuard strictly reports the frozen budget threshold.
- **The Empirical Bottleneck**: Validating statistical surveillance performance with narrow confidence intervals ($\pm 10\%$) requires expanding the benchmark set to 15–20 order-confirmed enforcement orders (such as Sadhna Broadcast, Superior Finlease, and Svarnim Trade Udyog).

