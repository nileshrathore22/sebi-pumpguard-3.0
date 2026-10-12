"""Resilient market data fetcher using yfinance with exponential backoff and dual raw/adjusted pricing."""

import time
from datetime import date
from typing import Any

import pandas as pd
import yfinance as yf

from app.core.logging import logger


class MarketDataFetcher:
    """Fetches NSE equity price history with retry logic and corporate action handling."""

    def __init__(self, max_retries: int = 3, backoff_base: float = 2.0):
        self.max_retries = max_retries
        self.backoff_base = backoff_base

    def fetch_symbol_history(
        self,
        symbol: str,
        start_date: str | date,
        end_date: str | date | None = None,
    ) -> pd.DataFrame:
        """Fetches historical price data from yfinance for an NSE ticker (SYMBOL.NS).

        Returns a DataFrame with columns:
        - date (date)
        - open_raw, high_raw, low_raw, close_raw, volume_raw
        - open_adj, high_adj, low_adj, close_adj, volume_adj
        - upper_circuit, lower_circuit, circuit_limit_pct
        """
        # Support both NSE (.NS) and BSE (.BO) tickers
        if symbol.endswith(".BO") or symbol.endswith(".NS"):
            ticker_symbol = symbol
        else:
            ticker_symbol = f"{symbol}.NS"

        start_str = start_date.isoformat() if isinstance(start_date, date) else str(start_date)
        end_str = end_date.isoformat() if isinstance(end_date, date) else (str(end_date) if end_date else None)

        df_raw = None
        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info(f"Fetching {ticker_symbol} from {start_str} to {end_str or 'latest'} (Attempt {attempt}/{self.max_retries})")
                ticker = yf.Ticker(ticker_symbol)
                # auto_adjust=False preserves raw OHLC and provides 'Adj Close'
                df_raw = ticker.history(
                    start=start_str,
                    end=end_str,
                    auto_adjust=False,
                    actions=True,
                )
                if df_raw is not None and not df_raw.empty:
                    break
                logger.warning(f"Empty data received for {ticker_symbol} on attempt {attempt}")
            except Exception as exc:
                logger.warning(f"Error fetching {ticker_symbol} on attempt {attempt}: {exc}")

            if attempt < self.max_retries:
                sleep_sec = self.backoff_base**attempt
                time.sleep(sleep_sec)

        if df_raw is None or df_raw.empty:
            logger.warning(f"No price data available for symbol {ticker_symbol}")
            return pd.DataFrame()

        return self._process_raw_dataframe(df_raw, symbol)

    def _process_raw_dataframe(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Standardizes raw dataframe into raw and split-adjusted columns."""
        df = df.copy()

        records: list[dict[str, Any]] = []

        # Sort chronologically
        df = df.sort_index()

        prev_close_raw = None

        for idx, row in df.iterrows():
            curr_date = idx.date() if hasattr(idx, "date") else pd.to_datetime(idx).date()
            c_raw = float(row.get("Close", 0.0))
            o_raw = float(row.get("Open", c_raw))
            h_raw = float(row.get("High", max(o_raw, c_raw)))
            l_raw = float(row.get("Low", min(o_raw, c_raw)))
            v_raw = float(row.get("Volume", 0.0))

            adj_close = float(row.get("Adj Close", c_raw))

            # Adjustment factor calculation
            factor = (adj_close / c_raw) if c_raw > 0 else 1.0

            # Adjusted prices
            c_adj = adj_close
            o_adj = o_raw * factor
            h_adj = h_raw * factor
            l_adj = l_raw * factor
            # Split-adjusted volume (inversely proportional to price multiplier)
            v_adj = (v_raw / factor) if factor > 0 else v_raw

            # Circuit limit estimation: standard Indian small-cap bands are 5%, 10%, or 20%
            circuit_pct = 0.05  # Default 5% standard surveillance band for micro/small caps
            upper_c = None
            lower_c = None
            if prev_close_raw and prev_close_raw > 0:
                upper_c = round(prev_close_raw * (1.0 + circuit_pct), 2)
                lower_c = round(prev_close_raw * (1.0 - circuit_pct), 2)

            prev_close_raw = c_raw

            records.append({
                "symbol": symbol,
                "date": curr_date,
                "open_raw": o_raw,
                "high_raw": h_raw,
                "low_raw": l_raw,
                "close_raw": c_raw,
                "volume_raw": v_raw,
                "open_adj": o_adj,
                "high_adj": h_adj,
                "low_adj": l_adj,
                "close_adj": c_adj,
                "volume_adj": v_adj,
                "upper_circuit": upper_c,
                "lower_circuit": lower_c,
                "circuit_limit_pct": circuit_pct,
            })

        return pd.DataFrame(records)
