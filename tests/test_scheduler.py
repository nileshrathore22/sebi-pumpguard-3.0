"""Tests for scheduled pipeline worker scoring and persistence."""

from datetime import date, timedelta

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db.models import Alert, AnomalyScore, Base, PriceHistory, Stock
from app.scheduler.worker import run_daily_pipeline, score_and_persist_symbol


def test_score_and_persist_symbol_and_pipeline_idempotent():
    """Verifies scoring persistence and alert creation without network calls."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)

    with session_factory() as db:
        db.add(Stock(symbol="TEST.NS", name="Test Equity", exchange="NSE"))
        rng = np.random.RandomState(42)
        start = date(2025, 1, 1)
        price = 100.0
        for i in range(140):
            d = start + timedelta(days=i)
            ret = rng.normal(0.001, 0.01)
            vol = 50000.0
            if i == 135:
                ret = 0.15
                vol = 5000000.0
            price = price * (1.0 + ret)
            db.add(
                PriceHistory(
                    symbol="TEST.NS",
                    date=d,
                    open_raw=price * 0.99,
                    high_raw=price * 1.02,
                    low_raw=price * 0.98,
                    close_raw=price,
                    volume_raw=vol,
                    open_adj=price * 0.99,
                    high_adj=price * 1.02,
                    low_adj=price * 0.98,
                    close_adj=price,
                    volume_adj=vol,
                )
            )
        db.commit()

        count1 = score_and_persist_symbol(db, "TEST.NS")
        assert count1 > 0

        # Idempotent re-score
        count2 = score_and_persist_symbol(db, "TEST.NS")
        assert count2 == count1
        rows = db.execute(select(AnomalyScore).where(AnomalyScore.symbol == "TEST.NS")).scalars().all()
        assert len(rows) == count1

        summary = run_daily_pipeline(db=db, symbols=["TEST.NS"], skip_fetch=True)
        assert summary["symbols_processed"] == 1
        assert summary["scored_counts"]["TEST.NS"] == count1
        alerts = db.execute(select(Alert).where(Alert.symbol == "TEST.NS")).scalars().all()
        assert len(alerts) == summary["alerts_generated"]
