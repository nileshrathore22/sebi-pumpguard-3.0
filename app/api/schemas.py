"""Pydantic v2 request and response schemas for PumpGuard REST API."""

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app: str
    environment: str
    disclaimer: str


class StockItem(BaseModel):
    symbol: str
    name: str
    exchange: str
    sector: str | None = None
    market_cap_band: str | None = None
    liquidity_band: str | None = None
    latest_score: float | None = None
    latest_score_date: date | None = None
    scored_days: int = 0
    flagged_days: int = 0
    flagged_per_1000: float = 0.0


class StockListResponse(BaseModel):
    count: int
    stocks: list[StockItem]
    disclaimer: str


class TopFactorItem(BaseModel):
    name: str
    value: float


class ScoreResponse(BaseModel):
    symbol: str
    as_of_date: str
    score: float
    top_factors: list[TopFactorItem]
    explanation: str
    disclaimer: str
    model_version: str | None = None
    threshold: float | None = None
    flagged: bool = False
    cached: bool = False
    feature_snapshot: dict[str, Any] = Field(default_factory=dict)
    sebi_cases: list[dict[str, Any]] = Field(default_factory=list)


class HistoryPoint(BaseModel):
    date: date
    open_raw: float
    high_raw: float
    low_raw: float
    close_raw: float
    volume_raw: float
    open_adj: float
    high_adj: float
    low_adj: float
    close_adj: float
    volume_adj: float
    score: float | None = None
    flagged: bool = False


class StockHistoryResponse(BaseModel):
    symbol: str
    count: int
    threshold: float
    history: list[HistoryPoint]
    disclaimer: str


class SEBICaseItem(BaseModel):
    case_id: str
    symbol: str
    exchange: str
    scrip_code: str | None = None
    precursor_start: date | None = None
    window_start: date
    window_end: date
    peak_date: date | None = None
    order_reference: str
    order_dates: str | None = None
    order_url: str
    description: str
    network_group: str | None = None
    label: int
    evidence_status: str | None = None
    verified: bool
    split: str
    source: str
    data_status: str
    caveats: str | None = None


class CaseListResponse(BaseModel):
    count: int
    cases: list[SEBICaseItem]
    disclaimer: str


class AlertItem(BaseModel):
    id: int
    symbol: str
    triggered_at: datetime
    score: float
    explanation_text: str
    status: str


class AlertListResponse(BaseModel):
    count: int
    alerts: list[AlertItem]
    disclaimer: str


class PipelineRunItem(BaseModel):
    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    status: str
    symbols_failed: dict[str, Any]
    cases_unavailable: dict[str, Any]
    report: dict[str, Any]


class PipelineRunListResponse(BaseModel):
    count: int
    runs: list[PipelineRunItem]
    disclaimer: str


class BacktestRequest(BaseModel):
    dry_run: bool = False
    embargo_days: int = 21
    target_alert_rate: float = 0.01


class BacktestResponse(BaseModel):
    status: str
    config_hash: str
    eligible_positive_count: int
    excluded_case_count: int
    calibration_report: dict[str, Any]
    primary_model: dict[str, Any]
    sensitivity_no_embargo: dict[str, Any]
    baselines: dict[str, Any]
    viva_warning: str | None = None
    disclaimer: str
