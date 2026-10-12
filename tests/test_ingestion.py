"""Comprehensive unit tests for Phase 1 data layer, models, ingestion, and resilience."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, PriceHistory, SEBICase, Stock
from app.ingestion.benchmark_loader import BenchmarkLoader
from app.ingestion.bhavcopy import BhavcopyParser
from app.ingestion.controls import NegativeControlGenerator
from app.ingestion.loader import MarketDataLoader


@pytest.fixture
def test_db():
    """In-memory SQLite database fixture for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine)
    session = testing_session()
    try:
        yield session
    finally:
        session.close()


def test_models_and_stock_registration(test_db):
    """Verify stock registration and ORM relationship creation."""
    loader = MarketDataLoader(test_db)
    stock = loader.ensure_stock_registered(
        symbol="INFIBEAM.NS",
        name="Infibeam Avenues Ltd",
        sector="Fintech",
        market_cap_band="Small Cap",
        liquidity_band="High",
    )
    assert stock.symbol == "INFIBEAM.NS"
    assert stock.exchange == "NSE"

    retrieved = test_db.execute(select(Stock).where(Stock.symbol == "INFIBEAM.NS")).scalar_one()
    assert retrieved.sector == "Fintech"


def test_idempotent_price_ingestion(test_db):
    """Verify that re-running price ingestion is idempotent and updates without duplicates."""
    loader = MarketDataLoader(test_db)

    # Initial batch of records
    records_1 = pd.DataFrame([
        {
            "symbol": "INFIBEAM.NS",
            "date": date(2024, 1, 15),
            "open_raw": 30.0,
            "high_raw": 32.0,
            "low_raw": 29.5,
            "close_raw": 31.5,
            "volume_raw": 1000000.0,
            "open_adj": 30.0,
            "high_adj": 32.0,
            "low_adj": 29.5,
            "close_adj": 31.5,
            "volume_adj": 1000000.0,
            "upper_circuit": 33.0,
            "lower_circuit": 27.0,
            "circuit_limit_pct": 0.05,
        },
        {
            "symbol": "INFIBEAM.NS",
            "date": date(2024, 1, 16),
            "open_raw": 31.5,
            "high_raw": 33.0,
            "low_raw": 31.0,
            "close_raw": 32.5,
            "volume_raw": 1200000.0,
            "open_adj": 31.5,
            "high_adj": 33.0,
            "low_adj": 31.0,
            "close_adj": 32.5,
            "volume_adj": 1200000.0,
            "upper_circuit": 34.0,
            "lower_circuit": 28.0,
            "circuit_limit_pct": 0.05,
        },
    ])

    loader.load_price_records(records_1)

    count_after_first = test_db.execute(select(PriceHistory)).scalars().all()
    assert len(count_after_first) == 2

    # Re-run same batch with updated close price (e.g. revised settlement)
    records_2 = records_1.copy()
    records_2.loc[records_2["date"] == date(2024, 1, 16), "close_raw"] = 32.8
    records_2.loc[records_2["date"] == date(2024, 1, 16), "close_adj"] = 32.8

    loader.load_price_records(records_2)

    count_after_second = test_db.execute(select(PriceHistory)).scalars().all()
    # Must still be exactly 2 rows (zero duplicate rows)
    assert len(count_after_second) == 2

    # Close price must be updated
    updated_row = test_db.execute(
        select(PriceHistory).where(PriceHistory.date == date(2024, 1, 16))
    ).scalar_one()
    assert updated_row.close_raw == 32.8


def test_postgres_idempotent_ingestion():
    """Verify that PostgreSQL native ON CONFLICT DO UPDATE runs without error in CI."""
    import os
    db_url = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
    if not db_url or not db_url.startswith("postgresql"):
        pytest.skip("PostgreSQL service container required (runs in GitHub Actions CI)")

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    pg_engine = create_engine(db_url)
    Base.metadata.create_all(pg_engine)
    session = sessionmaker(bind=pg_engine)()
    try:
        loader = MarketDataLoader(session)
        sample = pd.DataFrame([{
            "symbol": "CI_TEST.NS",
            "date": date(2024, 1, 1),
            "open_raw": 100.0, "high_raw": 105.0, "low_raw": 98.0, "close_raw": 102.0, "volume_raw": 50000.0,
            "open_adj": 100.0, "high_adj": 105.0, "low_adj": 98.0, "close_adj": 102.0, "volume_adj": 50000.0,
            "upper_circuit": 110.0, "lower_circuit": 90.0, "circuit_limit_pct": 0.05,
        }])
        loader.load_price_records(sample)
        # Re-run same batch
        loader.load_price_records(sample)
        rows = session.execute(select(PriceHistory).where(PriceHistory.symbol == "CI_TEST.NS")).scalars().all()
        assert len(rows) == 1
    finally:
        session.close()


def test_bhavcopy_parser_offline():
    """Verify Bhavcopy parser handles offline sample file without network requests."""
    parser = BhavcopyParser()
    sample_file = Path("data/samples/sample_bhavcopy.csv")
    assert sample_file.exists(), "Sample Bhavcopy fixture must exist"

    df = parser.parse_file(sample_file, target_symbols=["INFIBEAM.NS", "RPOWER.NS"])
    assert not df.empty
    assert len(df) == 2
    symbols = df["symbol"].tolist()
    assert "INFIBEAM.NS" in symbols
    assert "RPOWER.NS" in symbols

    # Check raw and adjusted prices populated
    row = df[df["symbol"] == "INFIBEAM.NS"].iloc[0]
    assert row["close_raw"] == 37.90
    assert row["close_adj"] == 37.90
    assert row["volume_raw"] == 12450000.0
    assert row["upper_circuit"] > row["close_raw"]


def test_bhavcopy_schema_drift_detection():
    """Verify Bhavcopy parser detects schema drift and raises BhavcopySchemaDriftError on mutated columns."""
    from app.ingestion.bhavcopy import BhavcopySchemaDriftError

    parser = BhavcopyParser()
    # Mutated corrupt columns missing required price fields
    corrupt_columns = ["RANDOM_COL_1", "RANDOM_COL_2", "SOME_OTHER_COL"]
    with pytest.raises(BhavcopySchemaDriftError) as exc_info:
        parser.validate_schema(corrupt_columns)

    assert "schema drift detected" in str(exc_info.value).lower()


def test_benchmark_loader_rejection_and_dry_run():
    """Verify that unverified rows are rejected in official mode and allowed in dry-run mode."""
    loader = BenchmarkLoader()

    # Official evaluation mode on templates (all verified=false)
    official_cases = loader.load_cases("data/benchmark/cases_template.csv", dry_run=False)
    # Must reject all unverified template rows
    assert len(official_cases) == 0

    # Dry-run mode on synthetic fixture file
    dry_run_cases = loader.load_cases("data/benchmark/synthetic_cases.csv", dry_run=True)
    assert len(dry_run_cases) > 0
    assert any(c["source"] == "synthetic" for c in dry_run_cases)
    assert any(c["case_id"].startswith("SYNTH_") for c in dry_run_cases)


def test_data_availability_audit(test_db):
    """Verify that cases missing market data are marked data_unavailable and reported."""
    loader = MarketDataLoader(test_db)
    bench_loader = BenchmarkLoader(test_db)

    # Ingest price data only for AVAILABLE.NS
    records = pd.DataFrame([
        {
            "symbol": "AVAILABLE.NS",
            "date": date(2024, 1, 15),
            "open_raw": 10.0,
            "high_raw": 11.0,
            "low_raw": 9.5,
            "close_raw": 10.5,
            "volume_raw": 50000.0,
            "open_adj": 10.0,
            "high_adj": 11.0,
            "low_adj": 9.5,
            "close_adj": 10.5,
            "volume_adj": 50000.0,
            "upper_circuit": 11.5,
            "lower_circuit": 9.5,
            "circuit_limit_pct": 0.05,
        }
    ])
    loader.load_price_records(records)

    test_cases = [
        {
            "case_id": "CASE_AVAIL",
            "symbol": "AVAILABLE.NS",
            "window_start": date(2024, 1, 10),
            "window_end": date(2024, 1, 20),
            "order_reference": "REF_01",
            "order_url": "https://example.com/01",
            "description": "Available stock",
            "label": 1,
            "verified": True,
            "split": "dev",
            "source": "sebi_official",
            "data_status": "available",
        },
        {
            "case_id": "CASE_MISSING",
            "symbol": "DELISTED.NS",
            "window_start": date(2024, 1, 10),
            "window_end": date(2024, 1, 20),
            "order_reference": "REF_02",
            "order_url": "https://example.com/02",
            "description": "Delisted missing stock",
            "label": 1,
            "verified": True,
            "split": "dev",
            "source": "sebi_official",
            "data_status": "available",
        },
    ]

    audited, report = bench_loader.audit_data_availability(test_cases)
    assert report["total_cases"] == 2
    assert report["available_cases"] == 1
    assert report["unavailable_cases"] == 1
    assert "DELISTED.NS" in report["unavailable_symbols"]

    # Sync to DB
    bench_loader.sync_to_database(audited)
    db_cases = test_db.execute(select(SEBICase)).scalars().all()
    assert len(db_cases) == 2
    delisted_case = test_db.execute(select(SEBICase).where(SEBICase.case_id == "CASE_MISSING")).scalar_one()
    assert delisted_case.data_status == "data_unavailable"


def test_matched_negative_control_generator():
    """Verify that negative controls match sector and exclude positive windows plus buffer."""
    ctrl_gen = NegativeControlGenerator(buffer_days=30)

    positives = [
        {
            "case_id": "PUMP_01",
            "symbol": "PUMP_SYM.NS",
            "sector": "Power",
            "window_start": date(2023, 3, 1),
            "window_end": date(2023, 4, 1),
            "split": "dev",
        }
    ]

    candidates = [
        {"symbol": "PUMP_SYM.NS", "sector": "Power", "liquidity_band": "Mid"},
        {"symbol": "CONTROL_SYM_1.NS", "sector": "Power", "liquidity_band": "Mid"},
        {"symbol": "OTHER_SYM.NS", "sector": "Pharma", "liquidity_band": "Mid"},
    ]

    controls = ctrl_gen.generate_matched_controls(positives, candidates, num_controls=1)
    assert len(controls) == 1
    ctrl = controls[0]
    assert ctrl["symbol"] == "CONTROL_SYM_1.NS"
    assert ctrl["label"] == 0
    assert ctrl["source"] == "matched_control"
    assert ctrl["window_start"] == date(2023, 3, 1)
