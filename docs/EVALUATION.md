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
