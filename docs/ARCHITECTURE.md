# PumpGuard System Architecture

## 1. Architectural Overview
PumpGuard is a backend-first quantitative anomaly detection and grounded explanation platform for Indian equity markets (NSE and BSE). Its core design guarantees strict separation between **quantitative detection** and **natural-language explanation**:

1. **Scheduled Pipeline Layer (`app/ingestion`, `app/features`, `app/detection`, `app/scheduler`)**
   - Fetches daily OHLCV market data via `yfinance` (with NSE/BSE Bhavcopy fallback) using exponential backoff and per-symbol failure isolation logged to `pipeline_runs`.
   - Stores both raw and split/bonus-adjusted prices in `price_history` via idempotent `ON CONFLICT (symbol, date) DO UPDATE` upserts, alongside `corporate_actions`.
   - Computes 11 strictly causal trailing-window features using `shift(1)` prior to every rolling aggregation (frozen in ADR-008).
   - Trains a Walk-Forward Isolation Forest every 21 trading sessions with a constant 21-day training embargo (`t <= D - 21`), normalizes raw scores via trailing percentile rank (`0-100`), and persists full `feature_snapshot` and `top_contributors` JSON payloads into `anomaly_scores`.
   - Generates grounded surveillance alerts in `alerts` when scores cross the pre-frozen 1% alert-rate budget threshold.

2. **Data Layer (`app/db`, `alembic`)**
   - Relational schema managed via SQLAlchemy 2.0 and Alembic migrations across 7 tables: `stocks`, `price_history`, `corporate_actions`, `sebi_cases`, `anomaly_scores`, `alerts`, and `pipeline_runs`.
   - Supports SQLite for fast unit tests and PostgreSQL 15+/16+ for production and CI.

3. **Serving & Explanation Layer (`app/api`, `app/cache`, `app/explain`)**
   - **FastAPI + Uvicorn** serves precomputed scores only—never fitting models during an HTTP request (ADR-005).
   - **Redis Cache-Aside** caches `score:{SYMBOL}` payloads with configurable TTL.
   - **LangGraph Grounded Explanation Layer** executes `load_score -> draft_explanation -> grounding_check -> [template_fallback] -> attach_disclaimer`, rejecting any hallucinated numbers/dates or banned accusatory terms (`fraud`, `scam`, `guaranteed`, `manipulation`, etc.).

4. **Client Layer (`dashboard/app.py`)**
   - **Streamlit + Plotly** interactive dashboard with 5 views: Home, Stock Score & Chart (gauge + candlestick/volume with flagged days), Benchmark Case Replay, Model Comparison, and Alerts & Operations. Every view displays the mandatory legal disclaimer banner.
