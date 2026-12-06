"""Idempotent database loader with UPSERT logic and per-symbol failure isolation."""

import uuid
from datetime import datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import PipelineRun, PriceHistory, Stock


class MarketDataLoader:
    """Idempotently loads market data records into database with zero duplicates on re-runs."""

    def __init__(self, db: Session):
        self.db = db
        self.is_sqlite = db.bind.dialect.name == "sqlite" if db.bind else False

    def ensure_stock_registered(
        self,
        symbol: str,
        name: str | None = None,
        sector: str | None = None,
        market_cap_band: str | None = None,
        liquidity_band: str | None = None,
    ) -> Stock:
        """Registers a stock in the database if it does not already exist."""
        if symbol.endswith(".BO"):
            clean_symbol = symbol
            exchange = "BSE"
        elif symbol.endswith(".NS"):
            clean_symbol = symbol
            exchange = "NSE"
        else:
            clean_symbol = f"{symbol}.NS"
            exchange = "NSE"

        stock = self.db.execute(select(Stock).where(Stock.symbol == clean_symbol)).scalar_one_or_none()
        if not stock:
            stock = Stock(
                symbol=clean_symbol,
                name=name or clean_symbol.split(".")[0],
                exchange=exchange,
                sector=sector,
                market_cap_band=market_cap_band,
                liquidity_band=liquidity_band,
            )
            self.db.add(stock)
            self.db.commit()
            self.db.refresh(stock)
        return stock

    def load_price_records(self, df: pd.DataFrame) -> tuple[int, int]:
        """Loads price records into price_history idempotently using dialect-specific UPSERT.

        Returns (inserted_count, updated_count).
        """
        if df.empty:
            return 0, 0

        # Group by symbol to ensure parent stock exists
        unique_symbols = df["symbol"].unique()
        for sym in unique_symbols:
            self.ensure_stock_registered(sym)

        records = df.to_dict(orient="records")
        if not records:
            return 0, 0

        upsert_fn = sqlite_insert if self.is_sqlite else pg_insert
        batch_size = 50 if self.is_sqlite else 500

        for idx in range(0, len(records), batch_size):
            chunk = records[idx : idx + batch_size]
            stmt = upsert_fn(PriceHistory).values(chunk)
            update_cols = {
                "open_raw": stmt.excluded.open_raw,
                "high_raw": stmt.excluded.high_raw,
                "low_raw": stmt.excluded.low_raw,
                "close_raw": stmt.excluded.close_raw,
                "volume_raw": stmt.excluded.volume_raw,
                "open_adj": stmt.excluded.open_adj,
                "high_adj": stmt.excluded.high_adj,
                "low_adj": stmt.excluded.low_adj,
                "close_adj": stmt.excluded.close_adj,
                "volume_adj": stmt.excluded.volume_adj,
                "upper_circuit": stmt.excluded.upper_circuit,
                "lower_circuit": stmt.excluded.lower_circuit,
                "circuit_limit_pct": stmt.excluded.circuit_limit_pct,
            }
            upsert_stmt = stmt.on_conflict_do_update(
                index_elements=["symbol", "date"],
                set_=update_cols,
            )
            self.db.execute(upsert_stmt)

        self.db.commit()

        logger.info(f"Successfully upserted {len(records)} rows into price_history")
        return len(records), 0

    def run_ingestion_pipeline(
        self,
        symbols: list[str],
        fetcher,
        start_date: str,
        end_date: str | None = None,
    ) -> PipelineRun:
        """Executes full ingestion pipeline across symbols with per-symbol failure isolation."""
        run_id = f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        pipeline_run = PipelineRun(
            run_id=run_id,
            started_at=datetime.utcnow(),
            status="running",
            symbols_failed={},
            cases_unavailable={},
            report={},
        )
        self.db.add(pipeline_run)
        self.db.commit()

        symbols_succeeded = []
        symbols_failed = {}
        total_rows_loaded = 0

        for symbol in symbols:
            try:
                df = fetcher.fetch_symbol_history(symbol, start_date=start_date, end_date=end_date)
                if df.empty:
                    logger.warning(f"Data unavailable for symbol {symbol}")
                    symbols_failed[symbol] = "Data unavailable or empty history returned"
                    continue

                loaded, _ = self.load_price_records(df)
                total_rows_loaded += loaded
                symbols_succeeded.append(symbol)
            except Exception as exc:
                logger.error(f"Failed ingestion for symbol {symbol}: {exc}")
                symbols_failed[symbol] = str(exc)

        # Update run status
        pipeline_run.finished_at = datetime.utcnow()
        pipeline_run.status = "completed" if not symbols_failed else ("partial" if symbols_succeeded else "failed")
        pipeline_run.symbols_failed = symbols_failed
        pipeline_run.report = {
            "total_requested": len(symbols),
            "symbols_succeeded": len(symbols_succeeded),
            "symbols_failed": len(symbols_failed),
            "total_rows_loaded": total_rows_loaded,
        }
        self.db.commit()
        self.db.refresh(pipeline_run)

        return pipeline_run
