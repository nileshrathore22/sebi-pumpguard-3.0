"""FastAPI application entrypoint and REST endpoints for PumpGuard."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import enforce_backtest_rate_limit, verify_admin_key
from app.api.schemas import (
    AlertItem,
    AlertListResponse,
    BacktestRequest,
    BacktestResponse,
    CaseListResponse,
    HealthResponse,
    HistoryPoint,
    PipelineRunItem,
    PipelineRunListResponse,
    ScoreResponse,
    SEBICaseItem,
    StockHistoryResponse,
    StockItem,
    StockListResponse,
    TopFactorItem,
)
from app.cache.client import CacheClient, cache_client
from app.core.config import settings
from app.core.constants import REGULATORY_DISCLAIMER
from app.core.logging import logger
from app.db.bootstrap import ensure_database_ready
from app.db.models import Alert, AnomalyScore, PipelineRun, PriceHistory, SEBICase, Stock
from app.db.session import get_db
from app.evaluation.runner import run_evaluation
from app.explain.graph import generate_grounded_explanation, load_score_payload_from_db

if settings.ENVIRONMENT != "test":
    ensure_database_ready()

FROZEN_EVAL_THRESHOLD = 97.30

app = FastAPI(
    title=settings.APP_NAME,
    description="Quantitative Anomaly Risk Detection API for Indian Small/Mid-Cap Stocks",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_stock(db: Session, symbol: str) -> Stock | None:
    """Resolves either exact symbol (VEDL.NS, DARSHANORNA.BO) or short ticker (VEDL, DARSHANORNA)."""
    raw = symbol.strip().upper()
    candidates = [raw]
    if not raw.endswith((".NS", ".BO")):
        candidates.extend([f"{raw}.NS", f"{raw}.BO"])

    for cand in candidates:
        stock = db.execute(select(Stock).where(Stock.symbol == cand)).scalar_one_or_none()
        if stock is not None:
            return stock
    return None


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Health check endpoint providing service status and legal disclaimer."""
    return HealthResponse(
        status="healthy",
        app=settings.APP_NAME,
        environment=settings.ENVIRONMENT,
        disclaimer=REGULATORY_DISCLAIMER,
    )


@app.get("/stocks", response_model=StockListResponse, tags=["Stocks"])
def list_stocks(db: Session = Depends(get_db)) -> StockListResponse:
    """Lists all monitored stocks along with their latest precomputed anomaly risk score."""
    stocks = db.execute(select(Stock).order_by(Stock.symbol.asc())).scalars().all()
    items: list[StockItem] = []

    for s in stocks:
        latest = db.execute(
            select(AnomalyScore)
            .where(AnomalyScore.symbol == s.symbol)
            .order_by(AnomalyScore.as_of_date.desc())
            .limit(1)
        ).scalar_one_or_none()
        all_scores = db.execute(
            select(AnomalyScore.score).where(AnomalyScore.symbol == s.symbol)
        ).scalars().all()
        n_scored = len(all_scores)
        n_flagged = sum(1 for sc in all_scores if sc >= FROZEN_EVAL_THRESHOLD)
        items.append(
            StockItem(
                symbol=s.symbol,
                name=s.name,
                exchange=s.exchange,
                sector=s.sector,
                market_cap_band=s.market_cap_band,
                liquidity_band=s.liquidity_band,
                latest_score=round(float(latest.score), 2) if latest else None,
                latest_score_date=latest.as_of_date if latest else None,
                scored_days=n_scored,
                flagged_days=n_flagged,
                flagged_per_1000=round((n_flagged / n_scored) * 1000.0, 2) if n_scored else 0.0,
            )
        )

    return StockListResponse(count=len(items), stocks=items, disclaimer=REGULATORY_DISCLAIMER)


@app.get("/stocks/{symbol}/history", response_model=StockHistoryResponse, tags=["Stocks"])
def get_stock_history(
    symbol: str,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    limit: int = Query(default=1500, ge=1, le=5000),
    db: Session = Depends(get_db),
) -> StockHistoryResponse:
    """Returns historical OHLCV prices joined with precomputed anomaly scores."""
    stock = _resolve_stock(db, symbol)
    if stock is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stock '{symbol}' not found in monitored universe.",
        )

    price_stmt = select(PriceHistory).where(PriceHistory.symbol == stock.symbol)
    if start_date is not None:
        price_stmt = price_stmt.where(PriceHistory.date >= start_date)
    if end_date is not None:
        price_stmt = price_stmt.where(PriceHistory.date <= end_date)
    price_stmt = price_stmt.order_by(PriceHistory.date.asc()).limit(limit)

    price_rows = db.execute(price_stmt).scalars().all()

    score_rows = db.execute(
        select(AnomalyScore).where(AnomalyScore.symbol == stock.symbol)
    ).scalars().all()
    score_map = {r.as_of_date: round(float(r.score), 2) for r in score_rows}

    history: list[HistoryPoint] = []
    for p in price_rows:
        sc = score_map.get(p.date)
        history.append(
            HistoryPoint(
                date=p.date,
                open_raw=p.open_raw,
                high_raw=p.high_raw,
                low_raw=p.low_raw,
                close_raw=p.close_raw,
                volume_raw=p.volume_raw,
                open_adj=p.open_adj,
                high_adj=p.high_adj,
                low_adj=p.low_adj,
                close_adj=p.close_adj,
                volume_adj=p.volume_adj,
                score=sc,
                flagged=bool(sc is not None and sc >= FROZEN_EVAL_THRESHOLD),
            )
        )

    return StockHistoryResponse(
        symbol=stock.symbol,
        count=len(history),
        threshold=FROZEN_EVAL_THRESHOLD,
        history=history,
        disclaimer=REGULATORY_DISCLAIMER,
    )


@app.get("/stocks/{symbol}/score", response_model=ScoreResponse, tags=["Stocks"])
def get_stock_score(
    symbol: str,
    refresh: bool = Query(default=False, description="Bypass Redis cache read"),
    db: Session = Depends(get_db),
) -> ScoreResponse:
    """Returns the latest precomputed anomaly score and grounded explanation (cache-aside)."""
    stock = _resolve_stock(db, symbol)
    if stock is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stock '{symbol}' not found in monitored universe.",
        )

    cache_key = CacheClient.score_key(stock.symbol)
    if not refresh:
        cached_payload = cache_client.get_json(cache_key)
        if cached_payload is not None:
            cached_payload["cached"] = True
            return ScoreResponse(**cached_payload)

    payload = load_score_payload_from_db(db, stock.symbol, threshold=FROZEN_EVAL_THRESHOLD)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No precomputed anomaly scores found for '{stock.symbol}'.",
        )

    exp_res = generate_grounded_explanation(payload, db=db)

    response_data = {
        "symbol": payload["symbol"],
        "as_of_date": payload["as_of_date"],
        "score": payload["score"],
        "top_factors": [TopFactorItem(**f) for f in payload["top_factors"]],
        "explanation": exp_res["explanation"],
        "disclaimer": REGULATORY_DISCLAIMER,
        "model_version": payload.get("model_version"),
        "threshold": payload.get("threshold"),
        "flagged": payload["score"] >= FROZEN_EVAL_THRESHOLD,
        "cached": False,
        "feature_snapshot": payload.get("feature_snapshot", {}),
        "sebi_cases": payload.get("sebi_cases", []),
    }

    cache_payload = dict(response_data)
    cache_payload["top_factors"] = [f.model_dump() for f in response_data["top_factors"]]
    cache_client.set_json(cache_key, cache_payload)

    return ScoreResponse(**response_data)


@app.get("/cases", response_model=CaseListResponse, tags=["Benchmark"])
def list_cases(db: Session = Depends(get_db)) -> CaseListResponse:
    """Lists SEBI benchmark cases with evidence status, verified flag, and order references."""
    rows = db.execute(select(SEBICase).order_by(SEBICase.case_id.asc())).scalars().all()
    items = [
        SEBICaseItem(
            case_id=r.case_id,
            symbol=r.symbol,
            exchange=r.exchange,
            scrip_code=r.scrip_code,
            precursor_start=r.precursor_start,
            window_start=r.window_start,
            window_end=r.window_end,
            peak_date=r.peak_date,
            order_reference=r.order_reference,
            order_dates=r.order_dates,
            order_url=r.order_url,
            description=r.description,
            network_group=r.network_group,
            label=r.label,
            evidence_status=r.evidence_status,
            verified=r.verified,
            split=r.split,
            source=r.source,
            data_status=r.data_status,
            caveats=r.caveats,
        )
        for r in rows
    ]
    return CaseListResponse(count=len(items), cases=items, disclaimer=REGULATORY_DISCLAIMER)


@app.get("/alerts", response_model=AlertListResponse, tags=["Alerts"])
def list_alerts(
    symbol: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> AlertListResponse:
    """Lists surveillance alerts triggered when precomputed scores cross the frozen threshold."""
    stmt = select(Alert)
    if symbol:
        stock = _resolve_stock(db, symbol)
        target = stock.symbol if stock else symbol.upper()
        stmt = stmt.where(Alert.symbol == target)
    stmt = stmt.order_by(Alert.triggered_at.desc()).limit(limit)
    rows = db.execute(stmt).scalars().all()
    items = [
        AlertItem(
            id=r.id,
            symbol=r.symbol,
            triggered_at=r.triggered_at,
            score=r.score,
            explanation_text=r.explanation_text,
            status=r.status,
        )
        for r in rows
    ]
    return AlertListResponse(count=len(items), alerts=items, disclaimer=REGULATORY_DISCLAIMER)


@app.get("/pipeline-runs", response_model=PipelineRunListResponse, tags=["Operations"])
def list_pipeline_runs(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> PipelineRunListResponse:
    """Lists recent ingestion and scoring pipeline runs."""
    rows = db.execute(
        select(PipelineRun).order_by(PipelineRun.started_at.desc()).limit(limit)
    ).scalars().all()
    items = [
        PipelineRunItem(
            run_id=r.run_id,
            started_at=r.started_at,
            finished_at=r.finished_at,
            status=r.status,
            symbols_failed=r.symbols_failed or {},
            cases_unavailable=r.cases_unavailable or {},
            report=r.report or {},
        )
        for r in rows
    ]
    return PipelineRunListResponse(count=len(items), runs=items, disclaimer=REGULATORY_DISCLAIMER)


@app.post(
    "/evaluate/backtest",
    response_model=BacktestResponse,
    tags=["Evaluation"],
    dependencies=[Depends(verify_admin_key), Depends(enforce_backtest_rate_limit)],
)
def run_backtest_endpoint(body: BacktestRequest | None = None) -> BacktestResponse:
    """Admin-protected, rate-limited endpoint to execute the retrospective benchmark evaluation."""
    req = body or BacktestRequest()
    result = run_evaluation(
        dry_run=req.dry_run,
        embargo_days=req.embargo_days,
        target_alert_rate=req.target_alert_rate,
    )
    return BacktestResponse(
        status=result["status"],
        config_hash=result["config_hash"],
        eligible_positive_count=result["eligible_positive_count"],
        excluded_case_count=result["excluded_case_count"],
        calibration_report=result["calibration_report"],
        primary_model=result["primary_model"],
        sensitivity_no_embargo=result["sensitivity_no_embargo"],
        baselines=result["baselines"],
        viva_warning=result.get("viva_warning"),
        disclaimer=REGULATORY_DISCLAIMER,
    )


@app.get("/report/download", tags=["Report"])
def download_completed_report() -> FileResponse:
    """Serves the completed project report PDF for direct browser download."""
    pdf_path = Path("report_assets/Nilesh_Rathore_Major_Project_Completed.pdf")
    if not pdf_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Completed project report PDF not found.",
        )
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename="Nilesh_Rathore_Major_Project_Completed.pdf",
    )


logger.info("PumpGuard API initialized successfully")
