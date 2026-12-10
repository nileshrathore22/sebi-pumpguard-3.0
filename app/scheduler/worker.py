"""Background scheduler worker for daily market data ingestion, scoring, and alert generation.

Usage:
    python -m app.scheduler.worker --once
    python -m app.scheduler.worker
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from apscheduler.schedulers.blocking import BlockingScheduler
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.cache.client import CacheClient, cache_client
from app.core.logging import logger
from app.db.models import AnomalyScore, PriceHistory, Stock
from app.db.session import SessionLocal
from app.detection.models import WalkForwardIsolationForest
from app.explain.alerts import generate_alerts_for_threshold
from app.features.engineer import TrailingFeatureEngineer
from app.ingestion.fetcher import MarketDataFetcher
from app.ingestion.loader import MarketDataLoader

FROZEN_THRESHOLD = 97.30
DEFAULT_START_DATE = "2018-01-01"


def load_universe_config(config_path: str = "config/universe.yaml") -> list[dict[str, Any]]:
    """Loads stock metadata from config/universe.yaml."""
    p = Path(config_path)
    if not p.exists():
        logger.warning(f"Universe config {config_path} not found")
        return []
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return list(data.get("symbols", []))


def load_universe_symbols(config_path: str = "config/universe.yaml") -> list[str]:
    """Returns list of ticker symbols from config/universe.yaml."""
    return [item["symbol"] for item in load_universe_config(config_path) if item.get("symbol")]


def sync_universe_metadata(db: Session, config_path: str = "config/universe.yaml") -> None:
    """Ensures stocks table has up-to-date sector, exchange, and band metadata."""
    for item in load_universe_config(config_path):
        sym = item["symbol"]
        stock = db.execute(select(Stock).where(Stock.symbol == sym)).scalar_one_or_none()
        if stock is None:
            stock = Stock(
                symbol=sym,
                name=item.get("name", sym),
                exchange=item.get("exchange", "NSE"),
                sector=item.get("sector"),
                market_cap_band=item.get("market_cap_band"),
                liquidity_band=item.get("liquidity_band"),
            )
            db.add(stock)
        else:
            stock.name = item.get("name", stock.name)
            stock.exchange = item.get("exchange", stock.exchange)
            stock.sector = item.get("sector", stock.sector)
            stock.market_cap_band = item.get("market_cap_band", stock.market_cap_band)
            stock.liquidity_band = item.get("liquidity_band", stock.liquidity_band)
    db.commit()


def score_and_persist_symbol(
    db: Session,
    symbol: str,
    embargo_bars: int = 21,
    min_train_bars: int = 60,
    refit_interval: int = 21,
) -> int:
    """Computes trailing features and walk-forward Isolation Forest scores for a symbol and upserts them."""
    rows = db.execute(
        select(PriceHistory)
        .where(PriceHistory.symbol == symbol)
        .order_by(PriceHistory.date.asc())
    ).scalars().all()

    if len(rows) < (min_train_bars + embargo_bars):
        logger.info(
            f"Skipping scoring for {symbol}: only {len(rows)} bars (< {min_train_bars + embargo_bars} required)"
        )
        return 0

    df = pd.DataFrame([
        {
            "date": r.date,
            "open_raw": r.open_raw,
            "high_raw": r.high_raw,
            "low_raw": r.low_raw,
            "close_raw": r.close_raw,
            "volume_raw": r.volume_raw,
            "open_adj": r.open_adj,
            "high_adj": r.high_adj,
            "low_adj": r.low_adj,
            "close_adj": r.close_adj,
            "volume_adj": r.volume_adj,
        }
        for r in rows
    ])

    engineer = TrailingFeatureEngineer()
    feat_df = engineer.compute_features(df)
    detector = WalkForwardIsolationForest(
        n_estimators=100,
        refit_interval=refit_interval,
        min_train_bars=min_train_bars,
        embargo_bars=embargo_bars,
        random_state=42,
    )
    scored_df = detector.fit_and_score_series(feat_df)
    if scored_df.empty:
        return 0

    valid = scored_df.dropna(subset=["anomaly_score_100"]).copy()
    if valid.empty:
        return 0

    records = []
    for _, row in valid.iterrows():
        as_of = row["date"]
        if isinstance(as_of, str):
            as_of = pd.to_datetime(as_of).date()
        records.append({
            "symbol": symbol,
            "as_of_date": as_of,
            "score": round(float(row["anomaly_score_100"]), 4),
            "feature_snapshot": row["feature_snapshot"],
            "top_contributors": row["top_contributors"],
            "model_version": str(row["model_version"]),
        })

    is_sqlite = db.bind.dialect.name == "sqlite" if db.bind else False
    upsert_fn = sqlite_insert if is_sqlite else pg_insert

    # Batch upserts to stay well below SQLite variable limits
    batch_size = 50 if is_sqlite else 200
    for idx in range(0, len(records), batch_size):
        chunk = records[idx : idx + batch_size]
        stmt = upsert_fn(AnomalyScore).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol", "as_of_date", "model_version"],
            set_={
                "score": stmt.excluded.score,
                "feature_snapshot": stmt.excluded.feature_snapshot,
                "top_contributors": stmt.excluded.top_contributors,
            },
        )
        db.execute(stmt)
    db.commit()

    cache_client.delete(CacheClient.score_key(symbol))
    logger.info(f"Persisted {len(records)} anomaly scores for {symbol}")
    return len(records)


def run_daily_pipeline(
    db: Session | None = None,
    symbols: list[str] | None = None,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = None,
    threshold: float = FROZEN_THRESHOLD,
    skip_fetch: bool = False,
) -> dict[str, Any]:
    """Executes the end-to-end daily ingestion, scoring, and alert generation pipeline."""
    own_session = db is None
    if own_session:
        db = SessionLocal()
    assert db is not None

    try:
        sync_universe_metadata(db)
        target_symbols = symbols or load_universe_symbols()
        run_id = None

        if not skip_fetch:
            fetcher = MarketDataFetcher()
            loader = MarketDataLoader(db)
            # yfinance treats `end` as exclusive, so add 1 day to include today's closing bar
            effective_end = end_date or (date.today() + timedelta(days=1)).isoformat()
            run_row = loader.run_ingestion_pipeline(
                symbols=target_symbols,
                fetcher=fetcher,
                start_date=start_date,
                end_date=effective_end,
            )
            run_id = run_row.run_id

        scored_counts: dict[str, int] = {}
        for sym in target_symbols:
            scored_counts[sym] = score_and_persist_symbol(db, sym)

        alerts = generate_alerts_for_threshold(db, threshold=threshold, symbols=target_symbols)
        summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "pipeline_run_id": run_id,
            "symbols_processed": len(target_symbols),
            "scored_counts": scored_counts,
            "alerts_generated": len(alerts),
        }
        logger.info(f"Daily pipeline complete: {summary}")
        return summary
    finally:
        if own_session:
            db.close()


def sync_live_group_a(
    db: Session | None = None,
    lookback_days: int = 45,
    threshold: float = FROZEN_THRESHOLD,
) -> dict[str, Any]:
    """Incrementally fetches live NSE bars for Group A surveillance equities and re-scores."""
    group_a_symbols = [s for s in load_universe_symbols() if s.endswith(".NS")]
    start_str = (date.today() - timedelta(days=lookback_days)).isoformat()
    end_str = (date.today() + timedelta(days=1)).isoformat()
    return run_daily_pipeline(
        db=db,
        symbols=group_a_symbols,
        start_date=start_str,
        end_date=end_str,
        threshold=threshold,
        skip_fetch=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="PumpGuard daily scheduler worker")
    parser.add_argument("--once", action="store_true", help="Run pipeline once and exit")
    parser.add_argument("--skip-fetch", action="store_true", help="Score existing DB prices without fetching")
    args = parser.parse_args()

    if args.once:
        run_daily_pipeline(skip_fetch=args.skip_fetch)
        return

    scheduler = BlockingScheduler(timezone="Asia/Kolkata")
    scheduler.add_job(run_daily_pipeline, "cron", hour=18, minute=30, id="daily_pumpguard_pipeline")
    logger.info("PumpGuard scheduler started (daily at 18:30 IST)")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("PumpGuard scheduler stopped")


if __name__ == "__main__":
    main()
