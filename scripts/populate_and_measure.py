"""Ingests the 10-stock Group A universe + Group B cases, populates corporate_actions,
runs walk-forward scoring, generates grounded alerts, and outputs Experiment 8 & 9 metrics.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf
from sqlalchemy import delete, select

from app.core.logging import logger
from app.db.models import (
    Alert,
    AnomalyScore,
    CorporateAction,
    PipelineRun,
    PriceHistory,
    Stock,
)
from app.db.session import SessionLocal
from app.evaluation.metrics import merge_alerts_into_episodes
from app.explain.alerts import generate_alerts_for_threshold
from app.explain.graph import (
    check_grounding,
    generate_grounded_explanation,
    load_score_payload_from_db,
)
from app.ingestion.fetcher import MarketDataFetcher
from app.ingestion.loader import MarketDataLoader
from app.scheduler.worker import (
    FROZEN_THRESHOLD,
    load_universe_symbols,
    score_and_persist_symbol,
    sync_universe_metadata,
)

GROUP_A_NAMES = {
    "VEDL.NS": "Vedanta",
    "ONGC.NS": "ONGC",
    "GROWW.NS": "Groww",
    "BHEL.NS": "BHEL",
    "SUZLON.NS": "Suzlon",
    "TMPV.NS": "Tata Motors",
    "SBIN.NS": "SBI",
    "ITC.NS": "ITC",
    "ADANIPORTS.NS": "Adani Ports",
    "BPCL.NS": "BPCL",
}


class FailingTestFetcher(MarketDataFetcher):
    """Test wrapper that forces one dummy symbol to fail for Experiment 1 failure isolation."""

    def fetch_symbol_history(self, symbol: str, start_date: str | date, end_date: str | date | None = None) -> pd.DataFrame:
        if symbol == "FAILTEST.NS":
            raise RuntimeError("Simulated upstream HTTP 503 timeout for FAILTEST.NS")
        return super().fetch_symbol_history(symbol, start_date, end_date)


def clean_stale_stocks(db) -> None:
    """Removes malformed *.BO.NS artifacts from earlier dev runs."""
    bad = ["DARSHANORNA.BO.NS", "UNISON.BO.NS", "SHARPLINE.BO.NS", "538944.BO"]
    for sym in bad:
        db.execute(delete(PriceHistory).where(PriceHistory.symbol == sym))
        db.execute(delete(AnomalyScore).where(AnomalyScore.symbol == sym))
        db.execute(delete(Alert).where(Alert.symbol == sym))
        db.execute(delete(CorporateAction).where(CorporateAction.symbol == sym))
        db.execute(delete(Stock).where(Stock.symbol == sym))
    db.commit()


def fetch_and_store_corporate_actions(db, symbols: list[str]) -> list[dict[str, Any]]:
    """Queries yfinance splits/dividends and seeds SEBI/demerger corporate actions."""
    db.execute(delete(CorporateAction))
    db.commit()

    recorded: list[dict[str, Any]] = []

    # Known SEBI case split adjustments & Tata Motors demerger documented in Report
    known_actions = [
        ("DARSHANORNA.BO", date(2022, 6, 10), "split", 5.0, "5:1 stock split reconciled against SEBI Order Table 24"),
        ("UNISON.BO", date(2022, 11, 18), "split", 10.0, "10:1 stock split reconciled against SEBI Order"),
        ("TMPV.NS", date(2025, 10, 1), "demerger", 1.0, "1:1 demerger of commercial-vehicle business; renamed TMPV from 2025-10-24"),
    ]
    for sym, ex_d, a_type, ratio, notes in known_actions:
        if db.execute(select(Stock).where(Stock.symbol == sym)).scalar_one_or_none():
            db.add(CorporateAction(symbol=sym, ex_date=ex_d, action_type=a_type, ratio=ratio, notes=notes))
            recorded.append({"symbol": sym, "ex_date": str(ex_d), "action_type": a_type, "ratio": ratio, "notes": notes})

    for sym in symbols:
        try:
            t = yf.Ticker(sym)
            actions_df = t.actions
            if actions_df is None or actions_df.empty:
                continue
            for idx, row in actions_df.iterrows():
                ex_d = idx.date() if hasattr(idx, "date") else pd.to_datetime(idx).date()
                if ex_d < date(2018, 1, 1):
                    continue
                split_val = float(row.get("Stock Splits", 0.0))
                div_val = float(row.get("Dividends", 0.0))
                if split_val and split_val != 0.0:
                    db.add(CorporateAction(
                        symbol=sym,
                        ex_date=ex_d,
                        action_type="split",
                        ratio=split_val,
                        notes=f"yfinance Stock Splits ratio={split_val}",
                    ))
                    recorded.append({"symbol": sym, "ex_date": str(ex_d), "action_type": "split", "ratio": split_val, "notes": "yfinance Stock Splits"})
                if div_val and div_val >= 10.0:  # Record material/special dividends (>= Rs 10/share) to avoid clutter
                    db.add(CorporateAction(
                        symbol=sym,
                        ex_date=ex_d,
                        action_type="special_dividend",
                        ratio=div_val,
                        notes=f"Material cash dividend Rs {div_val:.2f}/share",
                    ))
                    recorded.append({"symbol": sym, "ex_date": str(ex_d), "action_type": "special_dividend", "ratio": div_val, "notes": f"Dividend Rs {div_val:.2f}"})
        except Exception as exc:
            logger.warning(f"Could not fetch corporate actions for {sym}: {exc}")

    db.commit()
    return recorded


def main() -> None:
    db = SessionLocal()
    try:
        db.execute(delete(PipelineRun))
        db.commit()
        clean_stale_stocks(db)
        sync_universe_metadata(db)

        group_a_syms = list(GROUP_A_NAMES.keys())
        all_syms = load_universe_symbols()

        fetcher = MarketDataFetcher()
        loader = MarketDataLoader(db)

        # Fetch Group A from 2018-01-01 to 2026-12-06
        end_str = date.today().isoformat()
        logger.info("Fetching Group A 10-stock universe from 2018-01-01...")
        run1 = loader.run_ingestion_pipeline(group_a_syms, fetcher=fetcher, start_date="2018-01-01", end_date=end_str)

        # Also check if TMPV.NS has full history back to 2018; if yfinance only has post-rename dates, try TATAMOTORS.NS as fallback merge
        tmpv_count = db.execute(select(PriceHistory).where(PriceHistory.symbol == "TMPV.NS")).scalars().all()
        if len(tmpv_count) < 500:
            logger.info(f"TMPV.NS returned {len(tmpv_count)} rows; checking TATAMOTORS.NS history for pre-rename continuity")
            df_tm = fetcher.fetch_symbol_history("TATAMOTORS.NS", start_date="2018-01-01", end_date=end_str)
            if not df_tm.empty:
                df_tm["symbol"] = "TMPV.NS"
                loader.load_price_records(df_tm)

        # Experiment 1: Idempotent re-run on VEDL.NS + forced failure isolation run for Fig 6.1 & Fig 6.2
        before_cnt = len(db.execute(select(PriceHistory)).scalars().all())
        run_idempotent = loader.run_ingestion_pipeline(["VEDL.NS"], fetcher=fetcher, start_date="2026-01-01", end_date=end_str)
        after_cnt = len(db.execute(select(PriceHistory)).scalars().all())

        fail_fetcher = FailingTestFetcher()
        run_fail_iso = loader.run_ingestion_pipeline(["VEDL.NS", "FAILTEST.NS"], fetcher=fail_fetcher, start_date="2026-10-01", end_date=end_str)

        # Populate corporate_actions
        corp_actions = fetch_and_store_corporate_actions(db, group_a_syms)

        # Score all symbols in universe (Group A + Group B)
        scored_counts = {}
        for sym in all_syms:
            scored_counts[sym] = score_and_persist_symbol(db, sym, embargo_bars=21, min_train_bars=60, refit_interval=21)

        # Clear old alerts and generate fresh grounded alerts across Group A + Group B
        db.execute(delete(Alert))
        db.commit()
        alerts = generate_alerts_for_threshold(db, threshold=FROZEN_THRESHOLD, symbols=all_syms)

        # Compute Experiment 8 metrics (Table 6.8 & Table 6.9)
        table_68: list[dict[str, Any]] = []
        table_69_episodes: list[dict[str, Any]] = []
        total_scored = 0
        total_flagged = 0
        groww_60th_session = None
        groww_first_scored = None

        for sym, display_name in GROUP_A_NAMES.items():
            price_rows = db.execute(
                select(PriceHistory).where(PriceHistory.symbol == sym).order_by(PriceHistory.date.asc())
            ).scalars().all()
            score_rows = db.execute(
                select(AnomalyScore).where(AnomalyScore.symbol == sym).order_by(AnomalyScore.as_of_date.asc())
            ).scalars().all()

            if sym == "GROWW.NS":
                if len(price_rows) >= 60:
                    groww_60th_session = str(price_rows[59].date)
                if score_rows:
                    groww_first_scored = str(score_rows[0].as_of_date)

            n_scored = len(score_rows)
            flagged_rows = [r for r in score_rows if r.score >= FROZEN_THRESHOLD]
            n_flagged = len(flagged_rows)
            per_1000 = round((n_flagged / n_scored) * 1000.0, 2) if n_scored > 0 else 0.0

            if score_rows:
                max_row = max(score_rows, key=lambda r: r.score)
                high_score = round(float(max_row.score), 2)
                high_date = str(max_row.as_of_date)
            else:
                high_score = None
                high_date = "N/A"

            total_scored += n_scored
            total_flagged += n_flagged

            table_68.append({
                "symbol": sym,
                "stock": display_name,
                "total_price_bars": len(price_rows),
                "scored_days": n_scored,
                "flagged_days": n_flagged,
                "flagged_per_1000": per_1000,
                "highest_score": high_score,
                "date_of_highest_score": high_date,
            })

            if flagged_rows:
                score_by_date = {r.as_of_date: float(r.score) for r in flagged_rows}
                episodes = merge_alerts_into_episodes([r.as_of_date for r in flagged_rows], max_gap_days=3)
                for ep in episodes:
                    ep_dates = [d for d in score_by_date if ep["episode_start"] <= d <= ep["episode_end"]]
                    ep_peak = max(score_by_date[d] for d in ep_dates)
                    table_69_episodes.append({
                        "stock": display_name,
                        "symbol": sym,
                        "episode_start": str(ep["episode_start"]),
                        "episode_end": str(ep["episode_end"]),
                        "alert_days_count": ep["alert_days_count"],
                        "peak_score": round(ep_peak, 2),
                    })

        all_ten_summary = {
            "stock": "All ten",
            "scored_days": total_scored,
            "flagged_days": total_flagged,
            "flagged_per_1000": round((total_flagged / total_scored) * 1000.0, 2) if total_scored > 0 else 0.0,
        }

        # Experiment 9: Faithfulness of Explanation Layer across the 10 stocks
        exp9_tested = 0
        exp9_passed = 0
        exp9_details = []
        for sym in GROUP_A_NAMES:
            payload = load_score_payload_from_db(db, sym, threshold=FROZEN_THRESHOLD)
            if payload is None:
                continue
            exp9_tested += 1
            res = generate_grounded_explanation(payload, db=db)
            ok, errs = check_grounding(res["explanation"], payload)
            if res["grounding_passed"] and ok and not res["used_fallback"]:
                exp9_passed += 1
            exp9_details.append({
                "symbol": sym,
                "as_of_date": payload["as_of_date"],
                "score": payload["score"],
                "first_attempt_passed": res["grounding_passed"] and ok and not res["used_fallback"],
                "errors": errs,
            })

        report_out = {
            "experiment_1": {
                "initial_run_id": run1.run_id,
                "idempotent_run_id": run_idempotent.run_id,
                "rows_before_rerun": before_cnt,
                "rows_after_rerun": after_cnt,
                "failure_isolation_run_id": run_fail_iso.run_id,
                "failure_isolation_status": run_fail_iso.status,
                "symbols_failed": run_fail_iso.symbols_failed,
            },
            "groww_60th_session": groww_60th_session,
            "groww_first_scored_date": groww_first_scored,
            "table_6_8": table_68,
            "table_6_8_all_ten": all_ten_summary,
            "table_6_9_episodes": table_69_episodes,
            "corporate_actions": corp_actions,
            "experiment_9": {
                "passed": exp9_passed,
                "tested": exp9_tested,
                "pass_rate_pct": round((exp9_passed / exp9_tested) * 100.0, 2) if exp9_tested else 0.0,
                "details": exp9_details,
            },
            "alerts_count": len(alerts),
        }

        Path("data/artifacts").mkdir(parents=True, exist_ok=True)
        with open("data/artifacts/experiments_8_9_results.json", "w", encoding="utf-8") as f:
            json.dump(report_out, f, indent=2)

        print(json.dumps(report_out, indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
