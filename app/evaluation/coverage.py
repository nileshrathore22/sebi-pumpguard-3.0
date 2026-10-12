"""Data coverage and trading session density audit for benchmark cases."""

from datetime import date, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import PriceHistory


class CaseCoverageAuditor:
    """Audits trading session completeness, pre-window density, and zero-volume days for benchmark cases."""

    def __init__(self, db: Session, pre_window_days: int = 60):
        self.db = db
        self.pre_window_days = pre_window_days

    def audit_case(
        self,
        case_id: str,
        symbol: str,
        window_start: date,
        window_end: date,
        status: str,
    ) -> dict[str, Any]:
        """Calculates session coverage and illiquidity metrics for pre-window and manipulation window."""
        pre_start = window_start - timedelta(days=int(self.pre_window_days * 1.5))

        # Fetch price rows for pre-window + manipulation window
        stmt = (
            select(PriceHistory)
            .where(PriceHistory.symbol == symbol)
            .where(PriceHistory.date >= pre_start)
            .where(PriceHistory.date <= window_end)
            .order_by(PriceHistory.date.asc())
        )
        rows = self.db.execute(stmt).scalars().all()

        if not rows:
            return {
                "case_id": case_id,
                "symbol": symbol,
                "status": status,
                "pre_window_bars": 0,
                "case_window_bars": 0,
                "pre_window_zero_volume_days": 0,
                "case_window_zero_volume_days": 0,
                "pre_window_coverage_pct": 0.0,
                "case_window_coverage_pct": 0.0,
                "data_status": "data_unavailable",
            }

        df = pd.DataFrame([{
            "date": r.date,
            "volume": r.volume_raw,
            "close": r.close_raw,
        } for r in rows])

        # Separate pre-window and case window
        pre_df = df[df["date"] < window_start]
        case_df = df[(df["date"] >= window_start) & (df["date"] <= window_end)]

        # Business days calculation for coverage reference
        pre_b_days = max(len(pd.bdate_range(pre_start, window_start - timedelta(days=1))), 1)
        case_b_days = max(len(pd.bdate_range(window_start, window_end)), 1)

        pre_bars = len(pre_df)
        case_bars = len(case_df)

        pre_zero_vol = int((pre_df["volume"] == 0).sum()) if not pre_df.empty else 0
        case_zero_vol = int((case_df["volume"] == 0).sum()) if not case_df.empty else 0

        pre_cov = round(min(pre_bars / pre_b_days, 1.0) * 100.0, 1)
        case_cov = round(min(case_bars / case_b_days, 1.0) * 100.0, 1)

        return {
            "case_id": case_id,
            "symbol": symbol,
            "status": status,
            "pre_window_bars": pre_bars,
            "case_window_bars": case_bars,
            "pre_window_zero_volume_days": pre_zero_vol,
            "case_window_zero_volume_days": case_zero_vol,
            "pre_window_coverage_pct": pre_cov,
            "case_window_coverage_pct": case_cov,
            "data_status": "available" if case_bars > 0 else "data_unavailable",
        }
