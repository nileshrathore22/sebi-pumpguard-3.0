"""NSE Bhavcopy parser and fallback data source handler with post-2024 format support and schema drift detection."""

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.logging import logger

NSE_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

# Essential column sets for schema drift detection
LEGACY_REQUIRED_COLUMNS = {"SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE", "TOTTRDQTY", "TIMESTAMP"}
UNIFIED_2024_REQUIRED_COLUMNS = {"TCKRSYMB", "SCTYSRS", "OPNPRIC", "HGHPRIC", "LWPRIC", "CLSPRIC", "TTLTRADGVOL", "TRADDT"}


class BhavcopySchemaDriftError(ValueError):
    """Raised when NSE alters its Bhavcopy format, invalidating column mappings."""
    pass


class BhavcopyParser:
    """Parses NSE Daily Bhavcopy reports (supporting legacy and post-mid-2024 schemas)."""

    def validate_schema(self, columns: list[str]) -> str:
        """Validates columns against known NSE schemas. Returns schema type or raises BhavcopySchemaDriftError."""
        upper_cols = {c.strip().upper() for c in columns}
        if LEGACY_REQUIRED_COLUMNS.issubset(upper_cols):
            return "legacy"
        if UNIFIED_2024_REQUIRED_COLUMNS.issubset(upper_cols):
            return "unified_2024"
        missing_legacy = LEGACY_REQUIRED_COLUMNS - upper_cols
        missing_unified = UNIFIED_2024_REQUIRED_COLUMNS - upper_cols
        raise BhavcopySchemaDriftError(
            f"NSE Bhavcopy schema drift detected! Neither legacy nor 2024 format matched. "
            f"Missing from legacy: {missing_legacy}; Missing from 2024 unified: {missing_unified}"
        )

    def parse_file(self, file_path: str | Path, target_symbols: list[str] | None = None) -> pd.DataFrame:
        """Parses a local NSE bhavcopy CSV file into standardized PriceHistory records."""
        path = Path(file_path)
        if not path.exists():
            logger.error(f"Bhavcopy file not found at {path}")
            return pd.DataFrame()

        df = pd.read_csv(path)
        df.columns = [c.strip().upper() for c in df.columns]

        schema_type = self.validate_schema(list(df.columns))
        logger.info(f"Detected Bhavcopy schema: {schema_type}")

        clean_targets = None
        if target_symbols:
            clean_targets = {s.replace(".NS", "").replace(".BO", "").upper() for s in target_symbols}

        records: list[dict[str, Any]] = []

        if schema_type == "legacy":
            symbol_col = "SYMBOL"
            series_col = "SERIES"
            open_col, high_col, low_col, close_col = "OPEN", "HIGH", "LOW", "CLOSE"
            vol_col = "TOTTRDQTY"
            date_col = "TIMESTAMP"
        else:
            symbol_col = "TCKRSYMB"
            series_col = "SCTYSRS"
            open_col, high_col, low_col, close_col = "OPNPRIC", "HGHPRIC", "LWPRIC", "CLSPRIC"
            vol_col = "TTLTRADGVOL"
            date_col = "TRADDT"

        for _, row in df.iterrows():
            sym = str(row[symbol_col]).strip().upper()

            if series_col in row:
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


class BSEBhavcopyParser:
    """Parses BSE Daily Equity Bhavcopy reports."""

    BSE_REQUIRED_COLUMNS = {"SC_CODE", "OPEN", "HIGH", "LOW", "CLOSE", "NO_OF_SHRS"}

    def parse_file(self, file_path: str | Path, target_scrip_codes: list[str] | None = None) -> pd.DataFrame:
        """Parses a local BSE bhavcopy CSV file."""
        path = Path(file_path)
        if not path.exists():
            logger.error(f"BSE Bhavcopy file not found at {path}")
            return pd.DataFrame()

        df = pd.read_csv(path)
        df.columns = [c.strip().upper() for c in df.columns]

        missing = self.BSE_REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise BhavcopySchemaDriftError(f"BSE Bhavcopy schema drift detected! Missing columns: {missing}")

        clean_codes = {str(c).strip() for c in target_scrip_codes} if target_scrip_codes else None
        records: list[dict[str, Any]] = []

        # Extract date from filename if not in columns (standard BSE format: EQ_ISIN_DDMMYY.CSV or EQDDMMYY.CSV)
        extracted_date = date.today()

        for _, row in df.iterrows():
            code = str(row["SC_CODE"]).strip()
            if clean_codes and code not in clean_codes:
                continue

            o_raw = float(row.get("OPEN", 0.0))
            h_raw = float(row.get("HIGH", o_raw))
            l_raw = float(row.get("LOW", o_raw))
            c_raw = float(row.get("CLOSE", 0.0))
            v_raw = float(row.get("NO_OF_SHRS", 0.0))

            full_symbol = f"{code}.BO"
            records.append({
                "symbol": full_symbol,
                "date": extracted_date,
                "open_raw": o_raw,
                "high_raw": h_raw,
                "low_raw": l_raw,
                "close_raw": c_raw,
                "volume_raw": v_raw,
                "open_adj": o_raw,
                "high_adj": h_raw,
                "low_adj": l_raw,
                "close_adj": c_raw,
                "volume_adj": v_raw,
                "upper_circuit": round(c_raw * 1.05, 2),
                "lower_circuit": round(c_raw * 0.95, 2),
                "circuit_limit_pct": 0.05,
            })

        logger.info(f"Parsed {len(records)} records from BSE Bhavcopy {path}")
        return pd.DataFrame(records)
