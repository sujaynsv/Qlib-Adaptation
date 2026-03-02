"""
Step 1 — Fetch NSE NIFTY 50 Historical Data via Yahoo Finance
=============================================================

This script downloads daily OHLCV (Open, High, Low, Close, Volume) data for
all 50 NIFTY 50 constituents using the ``yfinance`` library, which pulls data
from Yahoo Finance.

**Why Yahoo Finance?**
    Microsoft's Qlib ships with data pipelines for Chinese (CSI300) and US
    markets only. There is no built-in NSE/BSE data provider. Yahoo Finance
    is the most accessible free source of Indian market data — tickers use
    the ``.NS`` suffix (e.g., ``RELIANCE.NS``).

**Output**:
    ``results/nse_nifty50.csv`` — a flat CSV with columns:
    ``date, symbol, open, high, low, close, volume``
    sorted by (symbol, date). This CSV is the input for the next step
    (``02_convert_to_qlib.py``).

Usage::

    python 01_fetch_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: NIFTY 50 constituent symbols on NSE (as of 2025).
NIFTY50_SYMBOLS: list[str] = [
    "ADANIENT",   "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL",        "BPCL",
    "BHARTIARTL", "BRITANNIA",  "CIPLA",      "COALINDIA",  "DRREDDY",
    "EICHERMOT",  "GRASIM",     "HCLTECH",    "HDFCBANK",   "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO",   "HINDUNILVR", "ICICIBANK",  "ITC",
    "INDUSINDBK", "INFY",       "JSWSTEEL",   "KOTAKBANK",  "LT",
    "M&M",        "MARUTI",     "NESTLEIND",  "NTPC",       "ONGC",
    "POWERGRID",  "RELIANCE",   "SBILIFE",    "SBIN",       "SHRIRAMFIN",
    "SUNPHARMA",  "TCS",        "TATACONSUM", "TATAMOTORS", "TATASTEEL",
    "TECHM",      "TITAN",      "TRENT",      "ULTRACEMCO", "WIPRO",
]

#: Yahoo Finance tickers — NSE symbols with the ``.NS`` suffix.
YF_TICKERS: list[str] = [f"{s}.NS" for s in NIFTY50_SYMBOLS]

#: Default start date for historical data download.
DEFAULT_START_DATE: str = "2015-01-01"

#: Path to the output CSV consumed by downstream scripts.
RESULTS_DIR: Path = Path("results")
OUTPUT_CSV: Path = RESULTS_DIR / "nse_nifty50.csv"

#: Column rename mapping: Yahoo Finance → our internal convention (lowercase).
_YF_COL_RENAMES: dict[str, str] = {
    "Date": "date",
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Volume": "volume",
}

#: Columns retained in the final output CSV (in order).
_OUTPUT_COLUMNS: list[str] = ["date", "symbol", "open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def fetch_nifty50_data(
    yf_symbols: list[str],
    nse_names: list[str],
    start: str = DEFAULT_START_DATE,
) -> pd.DataFrame:
    """Download daily OHLCV data for the given symbols from Yahoo Finance.

    Uses ``yf.download`` for a single bulk request (internally parallelized),
    then reshapes results into a tidy long-format DataFrame.

    Parameters
    ----------
    yf_symbols:
        Yahoo Finance ticker strings (e.g. ``["RELIANCE.NS", ...]``).
    nse_names:
        Corresponding clean NSE symbol names (e.g. ``["RELIANCE", ...]``).
    start:
        Start date for the download in ``YYYY-MM-DD`` format.

    Returns
    -------
    pd.DataFrame
        Columns: ``date, symbol, open, high, low, close, volume``.
        Sorted by ``(symbol, date)``.  Empty DataFrame if nothing was fetched.
    """
    tickers_str = " ".join(yf_symbols)
    print(f"Downloading {len(yf_symbols)} tickers from Yahoo Finance...")

    # Bulk download — single HTTP session, parallelized internally by yfinance.
    # ``auto_adjust=True`` gives dividend/split-adjusted OHLC prices.
    raw = yf.download(tickers_str, start=start, auto_adjust=True, threads=True)

    frames: list[pd.DataFrame] = []
    for yf_sym, nse_sym in zip(yf_symbols, nse_names):
        try:
            # When only 1 ticker is requested, yf.download returns a flat DF
            # (no multi-level columns).  Otherwise we need to slice by ticker.
            if len(yf_symbols) == 1:
                sym_df = raw.copy()
            elif "Ticker" in raw.columns.names:
                sym_df = raw.xs(yf_sym, level="Ticker", axis=1)
            else:
                sym_df = raw[yf_sym]

            sym_df = (
                sym_df
                .dropna(subset=["Close"])
                .reset_index()
                .rename(columns=_YF_COL_RENAMES)
            )
            sym_df["symbol"] = nse_sym
            sym_df = sym_df[_OUTPUT_COLUMNS]

            frames.append(sym_df)
            print(f"  {nse_sym}: {len(sym_df)} rows")
        except Exception as exc:
            print(f"  [WARN] Skipping {nse_sym}: {exc}")

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["symbol", "date"]).reset_index(drop=True)
    return combined


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Fetch all NIFTY 50 data and save to CSV."""
    data = fetch_nifty50_data(YF_TICKERS, NIFTY50_SYMBOLS)
    if data.empty:
        print("No data fetched — check your network connection.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nTotal rows: {data.shape[0]:,}  |  Columns: {list(data.columns)}")
    print(data.head())
    data.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
