"""Price reconciliation tests validating market data against published SEBI regulatory orders."""

from datetime import date

from app.ingestion.fetcher import MarketDataFetcher


def test_reconcile_darshan_orna_sebi_order_prices():
    """Validates Darshan Orna (DARSHANORNA.BO) against figures printed in SEBI Order QJA/GG/IVD/ID9/22235/2022-23.

    SEBI Order prints:
    - 2019-01-07 Close: ~100.50 (start of retail SMS campaign)
    - 2019-01-31 Close: ~111.60 (peak of retail SMS campaign)

    YFinance historical feed applies a 5:1 post-event corporate action adjustment factor.
    Reconciled unadjusted price = raw_close * 5.0.
    """
    fetcher = MarketDataFetcher()
    df = fetcher.fetch_symbol_history("DARSHANORNA.BO", start_date=date(2019, 1, 1), end_date=date(2019, 2, 5))
    assert not df.empty, "DARSHANORNA.BO data must be available from feed"

    # 2019-01-07 check
    row_07 = df[df["date"] == date(2019, 1, 7)]
    assert not row_07.empty, "Date 2019-01-07 must exist in Darshan Orna history"
    yf_close_07 = row_07.iloc[0]["close_raw"]
    yf_vol_07 = row_07.iloc[0]["volume_raw"]
    # 20.10 * 5.0 == 100.50
    reconciled_close_07 = round(yf_close_07 * 5.0, 2)
    assert abs(reconciled_close_07 - 100.50) < 0.2, f"Reconciled 2019-01-07 close {reconciled_close_07} does not match SEBI order 100.50"
    # Volume check against Table 24 of SEBI Order: 582,053 shares traded
    reconciled_vol_07 = round(yf_vol_07 / 5.0)
    assert abs(reconciled_vol_07 - 582053) < 10, f"Reconciled 2019-01-07 volume {reconciled_vol_07} does not match SEBI Table 24 (582,053)"

    # 2019-01-31 check
    row_31 = df[df["date"] == date(2019, 1, 31)]
    assert not row_31.empty, "Date 2019-01-31 must exist in Darshan Orna history"
    yf_close_31 = row_31.iloc[0]["close_raw"]
    # 22.32 * 5.0 == 111.60
    reconciled_close_31 = round(yf_close_31 * 5.0, 2)
    assert abs(reconciled_close_31 - 111.60) < 0.2, f"Reconciled 2019-01-31 close {reconciled_close_31} does not match SEBI order 111.60"

    # 2019-01-08 check against Table 24 of SEBI Order: 413,479 shares traded
    row_08 = df[df["date"] == date(2019, 1, 8)]
    assert not row_08.empty
    yf_vol_08 = row_08.iloc[0]["volume_raw"]
    reconciled_vol_08 = round(yf_vol_08 / 5.0)
    assert abs(reconciled_vol_08 - 413479) < 10, f"Reconciled 2019-01-08 volume {reconciled_vol_08} does not match SEBI Table 24 (413,479)"


def test_reconcile_unison_metals_sebi_order_prices():
    """Validates Unison Metals (UNISON.BO) against figures printed in SEBI Order WTM/AS/ISD/ISD-SEC-6/32028/2025-26.

    SEBI Order prints:
    - 2021-12-31 Close: ~53.85 (investigation period close)

    YFinance historical feed applies a 10:1 stock split ratio (close reads 5.385).
    Reconciled unadjusted price = raw_close * 10.0.
    """
    fetcher = MarketDataFetcher()
    df = fetcher.fetch_symbol_history("UNISON.BO", start_date=date(2021, 12, 1), end_date=date(2022, 1, 5))
    assert not df.empty, "UNISON.BO data must be available from feed"

    row_31 = df[df["date"] == date(2021, 12, 31)]
    assert not row_31.empty, "Date 2021-12-31 must exist in Unison history"
    yf_close_31 = row_31.iloc[0]["close_raw"]
    reconciled_31 = round(yf_close_31 * 10.0, 2)
    assert abs(reconciled_31 - 53.85) < 0.2, f"Reconciled 2021-12-31 close {reconciled_31} does not match SEBI order 53.85"
