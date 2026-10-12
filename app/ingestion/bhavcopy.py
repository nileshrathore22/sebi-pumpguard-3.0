"""NSE Bhavcopy parser and fallback data source handler with post-2024 format support."""

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.logging import logger

# Browser-like headers required to bypass NSE request blocking
NSE_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


class BhavcopyParser:
    """Parses NSE Daily Bhavcopy reports (supporting legacy and post-mid-2024 schemas)."""

    def parse_file(self, file_path: str | Path, target_symbols: list[str] | None = None) -> pd.DataFrame:
        """Parses a local NSE bhavcopy CSV file into standardized PriceHistory records.

        target_symbols: list of symbols (with or without .NS). If None, parses all equity rows.
        """
        path = Path(file_path)
        if not path.exists():
            logger.error(f"Bhavcopy file not found at {path}")
            return pd.DataFrame()

        df = pd.read_csv(path)
        # Normalize column names: uppercase and strip whitespace
        df.columns = [c.strip().upper() for c in df.columns]

        # Standardize target symbol list
        clean_targets = None
        if target_symbols:
            clean_targets = {s.replace(".NS", "").upper() for s in target_symbols}

        records: list[dict[str, Any]] = []

        # Identify schema type
        # New post-2024 NSE PR format: 'TckrSymb' or 'SYMBOL', 'OpnPric', 'HghPric', 'LwPric', 'ClsPric', 'TtlTradgVol'
        # Legacy Bhavcopy: 'SYMBOL', 'SERIES', 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'TOTTRDQTY', 'TIMESTAMP'

        symbol_col = "SYMBOL" if "SYMBOL" in df.columns else ("TCKRSYMB" if "TCKRSYMB" in df.columns else None)
        open_col = "OPEN" if "OPEN" in df.columns else ("OPNPRIC" if "OPNPRIC" in df.columns else "OPEN_PRICE")
        high_col = "HIGH" if "HIGH" in df.columns else ("HGHPRIC" if "HGHPRIC" in df.columns else "HIGH_PRICE")
        low_col = "LOW" if "LOW" in df.columns else ("LWPRIC" if "LWPRIC" in df.columns else "LOW_PRICE")
        close_col = "CLOSE" if "CLOSE" in df.columns else ("CLSPRIC" if "CLSPRIC" in df.columns else "CLOSE_PRICE")
        vol_col = "TOTTRDQTY" if "TOTTRDQTY" in df.columns else ("TTLTRADGVOL" if "TTLTRADGVOL" in df.columns else "TTL_TRD_QNTY")
        series_col = "SERIES" if "SERIES" in df.columns else ("SCTYSRS" if "SCTYSRS" in df.columns else None)
        date_col = "TIMESTAMP" if "TIMESTAMP" in df.columns else ("TRADEDT" if "TRADEDT" in df.columns else "DATE")

        if not symbol_col or not close_col:
            logger.error(f"Unrecognized Bhavcopy format in file {path}")
            return pd.DataFrame()

        for _, row in df.iterrows():
            sym = str(row[symbol_col]).strip().upper()

            # Filter for standard equity series (EQ / BE / SM)
            if series_col and series_col in row:
                series = str(row[series_col]).strip().upper()
                if series not in ("EQ", "BE", "SM", "ST"):
                    continue

            if clean_targets and sym not in clean_targets:
                continue

            raw_date_str = str(row.get(date_col, ""))
            parsed_date = self._parse_date_string(raw_date_str)
            if not parsed_date:
                continue

            o_raw = float(row.get(open_col, 0.0))
            h_raw = float(row.get(high_col, o_raw))
            l_raw = float(row.get(low_col, o_raw))
            c_raw = float(row.get(close_col, 0.0))
            v_raw = float(row.get(vol_col, 0.0))

            full_symbol = f"{sym}.NS"

            records.append({
                "symbol": full_symbol,
                "date": parsed_date,
                "open_raw": o_raw,
                "high_raw": h_raw,
                "low_raw": l_raw,
                "close_raw": c_raw,
                "volume_raw": v_raw,
                # In daily bhavcopy snapshots, adjusted prices match raw until corporate action re-weighting
                "open_adj": o_raw,
                "high_adj": h_raw,
                "low_adj": l_raw,
                "close_adj": c_raw,
                "volume_adj": v_raw,
                "upper_circuit": round(c_raw * 1.05, 2),
                "lower_circuit": round(c_raw * 0.95, 2),
                "circuit_limit_pct": 0.05,
            })

        logger.info(f"Parsed {len(records)} equity records from Bhavcopy {path}")
        return pd.DataFrame(records)

    def _parse_date_string(self, d_str: str) -> date | None:
        """Parses various NSE date formats: DD-MMM-YYYY, YYYY-MM-DD, DD/MM/YYYY."""
        d_str = d_str.strip()
        for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(d_str, fmt).date()
            except ValueError:
                continue
        return None
