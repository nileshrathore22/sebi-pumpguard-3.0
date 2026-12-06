# PumpGuard

**PumpGuard: A Quantitative Anomaly Detection and AI-Explained Trust-Scoring System for Indian Equity Markets**

> **Disclaimer:** PumpGuard provides quantitative anomaly risk scores for research and academic purposes only. Scores reflect statistical divergence from historical price-volume baselines and do NOT constitute an accusation of fraudulent conduct, market manipulation, or financial/investment advice.

## Key Features
- **Idempotent Data Layer (`app/ingestion`, `app/db`)**: Daily NSE/BSE OHLCV ingestion via `yfinance` + Bhavcopy fallback, corporate-actions tracking, and `ON CONFLICT` upserts.
- **Zero-Leakage Trailing Features (`app/features`)**: 11 strictly causal `shift(1)` features verified by automated truncation-equivalence tests (ADR-008).
- **Walk-Forward Detection (`app/detection`)**: Monthly-refitted Isolation Forest with 21-day embargo, trailing percentile normalization (0–100), plus rule-based and weak-supervised baselines.
- **Retrospective Evaluation (`app/evaluation`)**: Pre-frozen governance (ADR-009 / ADR-010), 95% Wilson confidence intervals, multi-level metrics (Case Recall, Episode Precision, Day FPR per 1,000 stock-days), and SEBI order price reconciliation.
- **LangGraph Grounded Explanation Layer (`app/explain`)**: Deterministic grounding gate verifying every number and date against stored payloads and blocking accusatory language, with template fallback.
- **FastAPI + Redis + Streamlit (`app/api`, `app/cache`, `dashboard`)**: Precomputed score serving with cache-aside TTL, admin-protected rate-limited backtest endpoint, and interactive 5-view dashboard.

## Quick Start
```powershell
python -m scripts.tasks ci
uvicorn app.api.main:app --port 8000
streamlit run dashboard/app.py --server.port 8501
```
Or with Docker Compose:
```bash
docker compose up -d
```
