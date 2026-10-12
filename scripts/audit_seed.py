"""Audits market data availability for benchmark seed cases."""

import json

from app.db.session import SessionLocal, init_db
from app.ingestion.benchmark_loader import BenchmarkLoader
from app.ingestion.fetcher import MarketDataFetcher
from app.ingestion.loader import MarketDataLoader


def main():
    init_db()
    db = SessionLocal()
    loader = BenchmarkLoader(db=db)
    cases = loader.load_cases("data/benchmark/pumpguard_cases_seed.csv", dry_run=True)

    fetcher = MarketDataFetcher()
    mkt_loader = MarketDataLoader(db)

    print(f"Loaded {len(cases)} cases with valid date windows from seed CSV:")
    for c in cases:
        sym = c["symbol"]
        print(f"-> {c['case_id']}: {sym} ({c['window_start']} to {c['window_end']})")
        try:
            df = fetcher.fetch_symbol_history(sym, start_date=c["window_start"], end_date=c["window_end"])
            if not df.empty:
                mkt_loader.load_price_records(df)
                print(f"   Success: {len(df)} daily trading bars loaded.")
            else:
                print("   Data Unavailable: 0 bars returned by data feed.")
        except Exception as exc:
            print(f"   Fetch Error for {sym}: {exc}")

    audited, report = loader.audit_data_availability(cases)
    loader.sync_to_database(audited)

    print("\n" + "=" * 50)
    print("DATA AVAILABILITY AUDIT REPORT")
    print("=" * 50)
    print(json.dumps(report, indent=2))
    print("=" * 50)


if __name__ == "__main__":
    main()
