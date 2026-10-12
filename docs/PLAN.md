# PumpGuard: Implementation Plan & Viva Defense Checklist

## 1. Project Overview & Scope
**PumpGuard** is a backend-first machine learning and quantitative anomaly detection platform designed for Indian small/mid-cap equities (NSE). It identifies statistically anomalous price-volume behavior characteristic of pump-and-dump manipulation, retrospectively evaluates detections against verified SEBI enforcement orders using grouped leave-one-case-out cross-validation, and utilizes LangGraph solely to generate deterministic, grounded explanations of precomputed quantitative risk scores.

---

## 2. Phase-by-Phase Roadmap & Milestones

### [x] Phase 0: Scaffold & Core Infrastructure
- [x] Initial repository layout & directory structure
- [x] Pydantic v2 settings configuration (`app/core/config.py`) & environment schema (`.env.example`)
- [x] Structured JSON/console logging (`app/core/logging.py`)
- [x] Architecture decisions log (`docs/DECISIONS.md`), risk register (`docs/RISKS.md`), and plan (`docs/PLAN.md`)
- [x] `Makefile` targets (`test`, `lint`, `backtest`, `up`, `ci`)
- [x] Base CI with GitHub Actions and PostgreSQL service container (`.github/workflows/ci.yml`)
- [x] Pre-commit configuration (`.pre-commit-config.yaml`)
- [x] Base test suite skeleton (`tests/test_scaffold.py`) passing with zero failures

### [x] Phase 1: Data Layer, Resilience & Ingestion
- [x] SQLAlchemy 2.0 ORM models: `stocks`, `price_history`, `sebi_cases`, `corporate_actions`, `anomaly_scores`, `alerts`, `pipeline_runs`
- [x] Alembic database migrations configuration
- [x] Resilient market data ingestion engine with exponential backoff and idempotent UPSERT on `(symbol, date)`
- [x] Adjusted price support for stock splits/bonuses and minimum liquidity filter (filtering zero-volume/illiquid halts)
- [x] NSE Bhavcopy fallback parser with data-availability health report
- [x] Benchmark loader (`cases_template.csv`) with strict schema verification and `docs/DATASET.md`
- [x] Universe configuration (`config/universe.yaml`) derived from verified cases plus 15–20 matched negative controls

### [x] Phase 2: Trailing-Window Feature Engineering
- [x] Trailing-only quantitative features computed with `closed='left'` to prevent self-dilution:
  - Log-volume Z-score relative to trailing 20-day and 60-day baseline
  - Multi-horizon momentum returns (1d, 3d, 5d) on split-adjusted prices
  - Volume-price divergence ratio
  - True range & volatility expansion against 30-day baseline
  - Price acceleration ($\Delta^2 P$, second difference of close)
  - Circuit-limit hit indicator (upper circuit freeze detection)
  - Turnover expansion relative to trailing 60-day median
- [x] Truncation-equivalence leakage test (`df[:D]` test): asserting that computing features up to date $D$ matches full dataset truncated at $D$
- [x] Mathematical formulations documented in `docs/EVALUATION.md` and ADR-008

### [x] Phase 3: Detection Engine & Walk-Forward Fitting
- [x] Walk-forward Isolation Forest: fit on historical data strictly before scoring date $D$, with periodic monthly refitting and embargo gap
- [x] Trailing-only feature normalization (percentile rank 0–100)
- [x] Baseline models:
  - Baseline 1: Rule-based composite z-score threshold
  - Baseline 2: Weak supervised Logistic Regression trained strictly on cross-validation dev splits
- [x] 0–100 Anomaly Risk Score normalization
- [x] Top-3 feature contributors calculated using deviation z-scores
- [x] Full feature vector snapshot persisted into JSONB `feature_snapshot`
- [x] Synthetic pump fixtures (`SYNTH_`) isolated and scoring determinism test suite passing

### [x] Phase 4: Retrospective Evaluation & Bias Audit
- [x] ADR-009 Statistical Governance frozen before scoring (Minimum-History Rule, Illiquid-regime tagging, constant embargo $E=21$, fixed global date `2018-01-01`)
- [x] Label-free threshold calibration executed solely on pooled non-case series
- [x] Evaluation metrics: Precision, Recall, F1, False Positive Rate (FPR defined as flagged days per 1,000 stock-days), and Alert Rate
- [x] Lead time measurement: days from case window start and from price peak to first alert
- [x] Wilson score confidence intervals for precision and recall
- [x] Embargo sensitivity audit ($E=21$ vs $E=0$) and baseline comparisons documented
- [x] Written bias audit in `docs/EVALUATION.md` and `docs/EXPERIMENTS.md` (EXP-003) confirming lack of look-ahead, fitting, or threshold leakage

### [ ] Phase 5: Grounded Explanation Layer (LangGraph)
- [ ] LangGraph state workflow: `load_score_payload` $\rightarrow$ `draft_explanation` $\rightarrow$ `grounding_check` $\rightarrow$ `format_response`
- [ ] Conditional fallback edge routing to deterministic template explainer on LLM failure or ungrounded draft
- [ ] Deterministic grounding check:
  - Exact match: all numerical figures and dates must exist in input JSON payload
  - Banned vocabulary: zero accusatory terms ("fraud", "manipulation", "guaranteed")
  - Allowed claim types only (describing statistical deviation from trailing mean)
- [ ] SQL lookup for SEBI case reference citations
- [ ] Alert generation task populating `alerts` table for scores crossing dev-calibrated threshold
- [ ] Explanation-faithfulness evaluation metric: first-pass grounding pass rate across $N$ test cases

### [ ] Phase 6: FastAPI Backend, Redis & Interactive Dashboard
- [ ] FastAPI REST API:
  - `GET /health`
  - `GET /stocks`
  - `GET /stocks/{symbol}/history`
  - `GET /stocks/{symbol}/score` (reads precomputed scores only; zero on-demand fitting)
  - `GET /cases`
  - `POST /evaluate/backtest` (protected with admin token, async runner, rate-limited)
- [ ] Redis caching layer with TTL
- [ ] Streamlit interactive dashboard:
  - High-impact score gauge (0–100 risk score)
  - Interactive candlestick chart with volume and flag markers
  - Viva Benchmark Replay view (stepping through case windows day by day)
  - Comparative backtest matrix (Isolation Forest vs. Baselines with indicative ROC/PR curves)

### [ ] Phase 7: Hardening, Containerization & Delivery
- [ ] Multi-container Docker Compose setup (`api`, `postgres`, `redis`, `dashboard`, `scheduler`)
- [ ] Background scheduler (APScheduler / worker) running daily ingestion and scoring jobs
- [ ] Complete documentation: `docs/ARCHITECTURE.md`, `docs/API.md`, `docs/RUNBOOK.md`, `README.md`
- [ ] Full CI/CD green status and 80%+ test coverage on core detection modules

### [ ] Phase 8: (Stretch Goal) Social Signals
- [ ] Feature-flagged social signal module with sample fixtures (disabled by default)
