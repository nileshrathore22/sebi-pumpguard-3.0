"""Audits market data availability and session coverage for benchmark seed cases."""

import json
from datetime import timedelta

from app.db.session import SessionLocal, init_db
from app.evaluation.coverage import CaseCoverageAuditor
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

    # Classify cases: 2 confirmed (DOL-2019, UML-2021) vs candidates
    confirmed_ids = {"SEBI-DOL-2019", "SEBI-UML-2021"}

    print("==================================================")
    print("FETCHING PRE-WINDOW & CASE-WINDOW DATA")
    print("==================================================")

    for c in cases:
        sym = c["symbol"]
        status = "order_confirmed" if c["case_id"] in confirmed_ids else "candidate"
        # Fetch with 90-day pre-window for warm-up baseline
        pre_start = c["window_start"] - timedelta(days=90)
        print(f"-> {c['case_id']} ({status}): {sym} [{pre_start} to {c['window_end']}]")
        try:
            df = fetcher.fetch_symbol_history(sym, start_date=pre_start, end_date=c["window_end"])
            if not df.empty:
                mkt_loader.load_price_records(df)
                print(f"   Success: {len(df)} bars loaded (including pre-window).")
            else:
                print("   Data Unavailable: 0 bars returned by data feed.")
        except Exception as exc:
            print(f"   Fetch Error for {sym}: {exc}")

    auditor = CaseCoverageAuditor(db=db, pre_window_days=60)
    coverage_reports = []

    for c in cases:
        status = "order_confirmed" if c["case_id"] in confirmed_ids else "candidate"
        rep = auditor.audit_case(
            case_id=c["case_id"],
            symbol=c["symbol"],
            window_start=c["window_start"],
            window_end=c["window_end"],
            status=status,
        )
        coverage_reports.append(rep)

    print("\n" + "=" * 65)
    print("PER-CASE DATA COVERAGE & ZERO-VOLUME AUDIT REPORT")
    print("=" * 65)
    print(json.dumps(coverage_reports, indent=2))
    print("=" * 65)


if __name__ == "__main__":
    main()
