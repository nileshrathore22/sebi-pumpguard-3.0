# PumpGuard Operations Runbook

## 1. Local Development Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

## 2. Database Migrations
```powershell
alembic upgrade head
```

## 3. Running the Ingestion & Scoring Pipeline Once
```powershell
python -m app.scheduler.worker --once
```
To re-score existing stored prices without fetching from external sources:
```powershell
python -m app.scheduler.worker --once --skip-fetch
```

## 4. Running the API & Dashboard Locally
Start FastAPI (port `8000`):
```powershell
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```
Start Streamlit Dashboard (port `8501`):
```powershell
streamlit run dashboard/app.py --server.port 8501
```

## 5. Docker Compose Deployment (One-Command Start)
Starts `postgres`, `redis`, `api`, `dashboard`, and `scheduler`:
```bash
docker compose up -d
```

## 6. Running Tests, Linter & Retrospective Backtest
```powershell
python -m scripts.tasks ci
python -m scripts.tasks backtest
```
