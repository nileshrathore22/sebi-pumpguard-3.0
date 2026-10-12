"""SQLAlchemy 2.0 ORM models for PumpGuard data layer."""

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    """Declarative base class with custom JSON dialect support."""

    type_annotation_map = {
        dict[str, Any]: JSON().with_variant(JSONB, "postgresql"),
    }


class Stock(Base):
    """Equities universe registry."""

    __tablename__ = "stocks"

    symbol: Mapped[str] = mapped_column(String(30), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    exchange: Mapped[str] = mapped_column(String(20), default="NSE", nullable=False)
    sector: Mapped[str | None] = mapped_column(String(100), nullable=True)
    market_cap_band: Mapped[str | None] = mapped_column(String(50), nullable=True)
    liquidity_band: Mapped[str | None] = mapped_column(String(50), nullable=True)

    # Relationships
    prices: Mapped[list["PriceHistory"]] = relationship("PriceHistory", back_populates="stock", cascade="all, delete-orphan")
    cases: Mapped[list["SEBICase"]] = relationship("SEBICase", back_populates="stock")
    scores: Mapped[list["AnomalyScore"]] = relationship("AnomalyScore", back_populates="stock")
    alerts: Mapped[list["Alert"]] = relationship("Alert", back_populates="stock")
    corporate_actions: Mapped[list["CorporateAction"]] = relationship("CorporateAction", back_populates="stock")


class CorporateAction(Base):
    """Tracks historical stock splits, bonuses, and adjustment factors."""

    __tablename__ = "corporate_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(30), ForeignKey("stocks.symbol", ondelete="CASCADE"), nullable=False)
    ex_date: Mapped[date] = mapped_column(Date, nullable=False)
    action_type: Mapped[str] = mapped_column(String(50), nullable=False)  # 'split', 'bonus', 'consolidation'
    ratio: Mapped[float] = mapped_column(Float, nullable=False)  # Multiplier factor (e.g. 5.0 for 5:1 bonus/split)
    notes: Mapped[str | None] = mapped_column(String(255), nullable=True)

    stock: Mapped["Stock"] = relationship("Stock", back_populates="corporate_actions")


class PriceHistory(Base):
    """Daily OHLCV market data containing both raw and split/bonus-adjusted prices."""

    __tablename__ = "price_history"
    __table_args__ = (
        UniqueConstraint("symbol", "date", name="uq_symbol_date"),
        Index("idx_price_symbol_date", "symbol", "date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(30), ForeignKey("stocks.symbol", ondelete="CASCADE"), nullable=False)
    date: Mapped[date] = mapped_column(Date, nullable=False)

    # Raw prices (essential for circuit-band hit detection)
    open_raw: Mapped[float] = mapped_column(Float, nullable=False)
    high_raw: Mapped[float] = mapped_column(Float, nullable=False)
    low_raw: Mapped[float] = mapped_column(Float, nullable=False)
    close_raw: Mapped[float] = mapped_column(Float, nullable=False)
    volume_raw: Mapped[float] = mapped_column(Float, nullable=False)

    # Adjusted prices (essential for percentage returns & momentum without corporate action distortion)
    open_adj: Mapped[float] = mapped_column(Float, nullable=False)
    high_adj: Mapped[float] = mapped_column(Float, nullable=False)
    low_adj: Mapped[float] = mapped_column(Float, nullable=False)
    close_adj: Mapped[float] = mapped_column(Float, nullable=False)
    volume_adj: Mapped[float] = mapped_column(Float, nullable=False)

    # Circuit limit and band metadata
    upper_circuit: Mapped[float | None] = mapped_column(Float, nullable=True)
    lower_circuit: Mapped[float | None] = mapped_column(Float, nullable=True)
    circuit_limit_pct: Mapped[float | None] = mapped_column(Float, nullable=True)

    stock: Mapped["Stock"] = relationship("Stock", back_populates="prices")


class SEBICase(Base):
    """SEBI confirmed enforcement cases and matched negative controls."""

    __tablename__ = "sebi_cases"

    case_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(30), ForeignKey("stocks.symbol"), nullable=False)
    exchange: Mapped[str] = mapped_column(String(20), default="NSE", nullable=False)
    scrip_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    precursor_start: Mapped[date | None] = mapped_column(Date, nullable=True)
    window_start: Mapped[date] = mapped_column(Date, nullable=False)
    window_end: Mapped[date] = mapped_column(Date, nullable=False)
    peak_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    order_reference: Mapped[str] = mapped_column(String(150), nullable=False)
    order_dates: Mapped[str | None] = mapped_column(String(100), nullable=True)
    order_url: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    network_group: Mapped[str | None] = mapped_column(String(100), nullable=True)
    label: Mapped[int] = mapped_column(Integer, default=1, nullable=False)  # 1 = anomaly/pump, 0 = negative control
    evidence_status: Mapped[str | None] = mapped_column(String(50), default="order_text_read", nullable=True)
    verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    split: Mapped[str] = mapped_column(String(20), default="dev", nullable=False)  # 'dev' or 'test'
    source: Mapped[str] = mapped_column(String(30), default="sebi_official", nullable=False)  # 'sebi_official' or 'synthetic'
    data_status: Mapped[str] = mapped_column(String(30), default="available", nullable=False)  # 'available' or 'data_unavailable'
    caveats: Mapped[str | None] = mapped_column(Text, nullable=True)

    stock: Mapped["Stock"] = relationship("Stock", back_populates="cases")


class AnomalyScore(Base):
    """Precomputed quantitative anomaly risk scores with full feature snapshot for auditability."""

    __tablename__ = "anomaly_scores"
    __table_args__ = (
        UniqueConstraint("symbol", "as_of_date", "model_version", name="uq_symbol_date_model"),
        Index("idx_score_symbol_date", "symbol", "as_of_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(30), ForeignKey("stocks.symbol"), nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)  # Normalized 0.0 - 100.0
    feature_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    top_contributors: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), default="v1.0-isolation-forest", nullable=False)

    stock: Mapped["Stock"] = relationship("Stock", back_populates="scores")


class Alert(Base):
    """Surveillance alerts triggered when precomputed risk scores exceed dev-calibrated threshold."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(30), ForeignKey("stocks.symbol"), nullable=False)
    triggered_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    explanation_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="active", nullable=False)  # 'active', 'reviewed', 'dismissed'

    stock: Mapped["Stock"] = relationship("Stock", back_populates="alerts")


class PipelineRun(Base):
    """Execution history and isolation log for ingestion and scoring pipeline runs."""

    __tablename__ = "pipeline_runs"

    run_id: Mapped[str] = mapped_column(String(50), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False)  # 'running', 'completed', 'failed', 'partial'
    symbols_failed: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB, "postgresql"), default=dict, nullable=False)
    cases_unavailable: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB, "postgresql"), default=dict, nullable=False)
    report: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB, "postgresql"), default=dict, nullable=False)
