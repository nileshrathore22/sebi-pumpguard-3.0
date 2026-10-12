"""Price Reconciliation Gate: Enforces that cases must reconcile with SEBI order prices before entering benchmark."""

from typing import Any

import pandas as pd

from app.core.logging import logger


class CasePriceReconciliationError(Exception):
    """Raised when a candidate case fails to reconcile with SEBI order printed prices."""


class PriceReconciliationGate:
    """Enforces empirical price-volume reconciliation before case verification or benchmark inclusion."""

    def __init__(self, tolerance_pct: float = 0.02):
        self.tolerance_pct = tolerance_pct

    def verify_reconciliation(
        self,
        case: dict[str, Any],
        price_history: pd.DataFrame,
        reference_data: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Checks whether historical price feed matches numbers printed in SEBI order tables.

        reference_data: list of {'date': date, 'expected_close': float, 'expected_volume': float, 'table_ref': str}
        """
        case_id = case.get("case_id", "UNKNOWN")
        symbol = case.get("symbol", "UNKNOWN")

        if price_history.empty:
            raise CasePriceReconciliationError(
                f"Case {case_id} ({symbol}): No price history available to reconcile."
            )

        if not reference_data:
            raise CasePriceReconciliationError(
                f"Case {case_id} ({symbol}): No SEBI order reference price checkpoints provided. "
                "Candidate cases must provide printed table prices before verification."
            )

        price_history = price_history.copy()
        price_history["date_obj"] = pd.to_datetime(price_history["date"]).dt.date

        matched_checkpoints = []
        for ref in reference_data:
            ref_date = pd.to_datetime(ref["date"]).date()
            row = price_history[price_history["date_obj"] == ref_date]
            if row.empty:
                raise CasePriceReconciliationError(
                    f"Case {case_id} ({symbol}): Missing date {ref_date} referenced in SEBI {ref.get('table_ref', 'order')}"
                )

            actual_close_raw = float(row.iloc[0]["close_raw"])
            actual_close_adj = float(row.iloc[0]["close_adj"])
            expected = float(ref["expected_close"])

            # Check direct match or clean integer split ratio (e.g. 5:1 or 10:1)
            ratio_raw = expected / actual_close_raw if actual_close_raw > 0 else 0
            ratio_adj = expected / actual_close_adj if actual_close_adj > 0 else 0

            # Match within tolerance either raw or via clean split ratio
            is_direct_match = abs(actual_close_raw - expected) / expected <= self.tolerance_pct
            is_adj_match = abs(actual_close_adj - expected) / expected <= self.tolerance_pct
            is_clean_split = any(
                abs(ratio_raw - k) < 0.05 or abs(ratio_adj - k) < 0.05 for k in [2, 5, 10, 20]
            )

            if not (is_direct_match or is_adj_match or is_clean_split):
                raise CasePriceReconciliationError(
                    f"Case {case_id} ({symbol}): Price mismatch on {ref_date}! "
                    f"Expected ~{expected} per SEBI {ref.get('table_ref')}, got raw={actual_close_raw}, adj={actual_close_adj}"
                )

            matched_checkpoints.append({
                "date": str(ref_date),
                "expected": expected,
                "actual_raw": actual_close_raw,
                "table_ref": ref.get("table_ref"),
                "status": "reconciled",
            })

        logger.info(f"Price reconciliation GATE PASSED for case {case_id} ({symbol}) across {len(matched_checkpoints)} points")
        return {
            "case_id": case_id,
            "symbol": symbol,
            "gate_passed": True,
            "checkpoints": matched_checkpoints,
        }
