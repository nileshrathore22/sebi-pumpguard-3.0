# PumpGuard REST API Reference

Base URL (local): `http://localhost:8000`
Interactive OpenAPI (Swagger) UI: `http://localhost:8000/docs`

## Endpoints

| Method & Path | Access | Description |
| :--- | :--- | :--- |
| `GET /health` | Public | Liveness check returning service status and mandatory disclaimer. |
| `GET /stocks` | Public | Lists monitored equities with metadata and latest precomputed anomaly score. |
| `GET /stocks/{symbol}/history` | Public | Returns raw/adjusted OHLCV price history joined with precomputed anomaly scores and threshold flags. |
| `GET /stocks/{symbol}/score` | Public | Returns the latest precomputed score, top-3 contributing factors, grounded explanation, and disclaimer (Redis cache-aside). Never fits a model during request. |
| `GET /cases` | Public | Lists SEBI benchmark cases with order references, windows, evidence status, verified flag, and caveats. |
| `GET /alerts` | Public | Lists surveillance alerts generated when precomputed scores cross the frozen threshold. |
| `GET /pipeline-runs` | Public | Lists ingestion pipeline execution logs and isolated failed symbols. |
| `POST /evaluate/backtest` | Admin (`X-Admin-Key`), Rate-Limited | Executes the retrospective benchmark evaluation and returns metrics + config hash. |

## Authentication & Rate Limiting
- `POST /evaluate/backtest` requires the `X-Admin-Key` HTTP header matching `ADMIN_API_KEY`.
- Missing key returns `401 Unauthorized`; invalid key returns `403 Forbidden`.
- Exceeding `RATE_LIMIT_PER_MINUTE` returns `429 Too Many Requests`.
