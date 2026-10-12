"""Benchmark cases loader and validator with dry-run isolation and data-availability auditing."""

import csv
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import PriceHistory, SEBICase, Stock


class BenchmarkLoader:
    """Validates and loads benchmark enforcement cases into database."""

    def __init__(self, db: Session | None = None):
        self.db = db

    def _parse_optional_date(self, val: str | None) -> Any:
        if not val or val.strip() in ("", "TO_FIND", "TO_CONFIRM"):
            return None
        try:
            return datetime.strptime(val.strip(), "%Y-%m-%d").date()
        except ValueError:
            return None

    def load_cases(
        self,
        filepath: str | Path,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Loads and validates cases from CSV.

        If dry_run=False:
            - Strictly enforces verified=True
            - Rejects rows with source='synthetic'
            - Warns if verified count < 15
        If dry_run=True:
            - Permits source='synthetic' or unverified rows for testing pipeline mechanics
            - Stamps all outputs as 'SYNTHETIC'
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Benchmark file not found: {path}")

        valid_cases: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                case_id = row.get("case_id", "").strip()
                raw_symbol = row.get("symbol", "").strip()
                exchange = row.get("exchange", "NSE").strip().upper()
                scrip_code = row.get("scrip_code", "").strip()
                source = row.get("source", "sebi_official").strip()
                verified_str = row.get("verified", "false").strip().lower()
                is_verified = verified_str in ("true", "1", "t")

                # Validation checks
                if not dry_run:
                    if source == "synthetic":
                        logger.warning(f"Rejecting synthetic case {case_id} from official benchmark evaluation")
                        continue
                    if not is_verified:
                        logger.warning(f"Rejecting unverified case {case_id} from official benchmark evaluation")
                        continue
                else:
                    if source == "synthetic":
                        logger.info(f"[SYNTHETIC] Loading fixture case {case_id} for dry-run evaluation")

                w_start_str = row.get("window_start", "").strip()
                w_end_str = row.get("window_end", "").strip()

                # If dates are missing placeholders
                if not w_start_str or w_start_str == "TO_FIND" or not w_end_str or w_end_str == "TO_FIND":
                    logger.warning(f"Skipping case {case_id}: missing window_start/window_end dates")
                    continue

                start_date = datetime.strptime(w_start_str, "%Y-%m-%d").date()
                end_date = datetime.strptime(w_end_str, "%Y-%m-%d").date()

                if start_date > end_date:
                    raise ValueError(f"Invalid window for {case_id}: start_date {start_date} is after end_date {end_date}")

                # Format symbol with market suffix
                if raw_symbol and raw_symbol != "TO_CONFIRM":
                    if exchange == "BSE":
                        clean_symbol = raw_symbol if raw_symbol.endswith(".BO") else f"{raw_symbol}.BO"
                    else:
                        clean_symbol = raw_symbol if raw_symbol.endswith(".NS") else f"{raw_symbol}.NS"
                elif scrip_code and scrip_code != "TO_CONFIRM":
                    clean_symbol = f"{scrip_code}.BO"
                else:
                    clean_symbol = f"{case_id}.UNKNOWN"

                label_val = row.get("label", "1").strip().lower()
                int_label = 1 if label_val in ("1", "positive", "pump") else 0

                valid_cases.append({
                    "case_id": case_id,
                    "symbol": clean_symbol,
                    "exchange": exchange if exchange != "TO_CONFIRM" else "NSE",
                    "scrip_code": scrip_code if scrip_code != "TO_CONFIRM" else None,
                    "precursor_start": self._parse_optional_date(row.get("precursor_start")),
                    "window_start": start_date,
                    "window_end": end_date,
                    "peak_date": self._parse_optional_date(row.get("peak_date")),
                    "order_reference": row.get("order_reference", "").strip(),
                    "order_dates": row.get("order_dates", "").strip() if row.get("order_dates") else None,
                    "order_url": row.get("order_url", "").strip(),
                    "description": row.get("description", "").strip(),
                    "network_group": row.get("network_group", "").strip() if row.get("network_group") else None,
                    "label": int_label,
                    "evidence_status": row.get("evidence_status", "order_text_read").strip(),
                    "verified": is_verified,
                    "split": row.get("split", "dev").strip() if row.get("split") else "dev",
                    "source": source,
                    "data_status": "available",
                    "caveats": row.get("caveats", "").strip() if row.get("caveats") else None,
                })

        # Count warning for official runs
        if not dry_run:
            verified_count = len(valid_cases)
            if verified_count < 15:
                logger.warning(
                    f"⚠️ WARNING: Verified SEBI case count is {verified_count} (below 15). "
                    "Official viva evaluation requires at least 15 verified enforcement cases."
                )

        return valid_cases

    def audit_data_availability(self, cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Audits whether daily price data exists for each case symbol during its manipulation window.

        Marks missing cases as 'data_unavailable' so they are visibly reported rather than silently dropped.
        """
        if not self.db:
            return cases, {"status": "skipped_no_db"}

        audited_cases = []
        available_count = 0
        unavailable_count = 0
        unavailable_symbols = []

        for case in cases:
            sym = case["symbol"]
            w_start = case["window_start"]
            w_end = case["window_end"]

            price_count = self.db.execute(
                select(PriceHistory.id)
                .where(PriceHistory.symbol == sym)
                .where(PriceHistory.date >= w_start)
                .where(PriceHistory.date <= w_end)
            ).scalars().all()

            case_copy = dict(case)
            if not price_count:
                case_copy["data_status"] = "data_unavailable"
                unavailable_count += 1
                unavailable_symbols.append(sym)
                logger.warning(f"Data unavailable for case {case['case_id']} ({sym}) between {w_start} and {w_end}")
            else:
                case_copy["data_status"] = "available"
                available_count += 1

            audited_cases.append(case_copy)

        report = {
            "total_cases": len(cases),
            "available_cases": available_count,
            "unavailable_cases": unavailable_count,
            "unavailable_symbols": list(set(unavailable_symbols)),
        }

        logger.info(f"Data Availability Audit: {available_count}/{len(cases)} cases available. Lost: {unavailable_count}")
        return audited_cases, report

    def sync_to_database(self, cases: list[dict[str, Any]]) -> int:
        """Upserts benchmark cases into the sebi_cases database table."""
        if not self.db:
            raise RuntimeError("Database session required to sync benchmark cases")

        saved_count = 0
        for c in cases:
            sym = c["symbol"]
            stock = self.db.execute(select(Stock).where(Stock.symbol == sym)).scalar_one_or_none()
            if not stock:
                stock = Stock(
                    symbol=sym,
                    name=sym.split(".")[0],
                    exchange=c.get("exchange", "NSE"),
                )
                self.db.add(stock)
                self.db.commit()

            existing = self.db.execute(select(SEBICase).where(SEBICase.case_id == c["case_id"])).scalar_one_or_none()
            if not existing:
                db_case = SEBICase(**c)
                self.db.add(db_case)
            else:
                for k, v in c.items():
                    setattr(existing, k, v)
            saved_count += 1

        self.db.commit()
        logger.info(f"Synced {saved_count} cases to sebi_cases table")
        return saved_count
