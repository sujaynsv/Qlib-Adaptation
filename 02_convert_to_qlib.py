"""
Step 2 — Convert NSE CSV Data to Qlib's On-Disk Binary Format
==============================================================

Microsoft's Qlib stores market data in a custom binary layout for fast,
memory-mapped reads during feature engineering and backtesting.  This script
converts the flat CSV produced by Step 1 (``01_fetch_data.py``)
into that binary format so Qlib can treat Indian NSE data exactly like its
built-in Chinese or US datasets.

**Qlib's on-disk layout** (under ``~/.qlib/qlib_data/in_data/``)::

    calendars/
        day.txt                       ← one date per line (YYYY-MM-DD)
    instruments/
        nifty50.txt                   ← SYMBOL<TAB>start_date<TAB>end_date
        all.txt                       ← same, required by some Qlib internals
    features/
        <symbol_lowercase>/
            open.day.bin              ← binary: [start_idx_f32, val0, val1, …]
            high.day.bin
            low.day.bin
            close.day.bin
            volume.day.bin
            factor.day.bin            ← adjustment factor (1.0 for pre-adjusted)
            change.day.bin            ← daily % price change

**Binary file format**:
    Each ``.day.bin`` file stores little-endian float32 values.  The first
    float is the *calendar start index* (the row in ``calendars/day.txt``
    corresponding to the symbol's first trading day).  All subsequent floats
    are the feature values in calendar order.

**Region hack**:
    Qlib has no ``REG_IN`` constant for India.  We reuse ``REG_US`` because
    its default ``trade_unit=1`` is compatible with NSE (no fractional shares).

Usage::

    python 02_convert_to_qlib.py

The script converts the data *and* runs a quick smoke-test query via Qlib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Path to the CSV produced by Step 1 (``01_fetch_data.py``).
INPUT_CSV: str = str(Path("results") / "nse_nifty50.csv")

#: Root directory where the converted Qlib binary data will be written.
#: Follows the same convention as Qlib's ``cn_data`` / ``us_data`` folders.
INDIA_DATA_DIR: Path = Path.home() / ".qlib" / "qlib_data" / "in_data"

#: OHLCV columns present in the input CSV that map 1-to-1 to Qlib features.
OHLCV_COLUMNS: list[str] = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Binary writer
# ---------------------------------------------------------------------------

def _write_bin(path: Path, start_index: int, values: np.ndarray) -> None:
    """Write a single feature column in Qlib's binary format.

    File layout (all little-endian float32):

    +-----+--------+--------+-----+--------+
    | idx |  v[0]  |  v[1]  | ... | v[N-1] |
    +-----+--------+--------+-----+--------+

    Parameters
    ----------
    path:
        Destination ``.day.bin`` file (parent directories created as needed).
    start_index:
        The 0-based index into the global calendar for the first value.
    values:
        1-D NumPy array of feature values (will be cast to float32).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fp:
        np.hstack([start_index, values]).astype("<f").tofile(fp)


# ---------------------------------------------------------------------------
# Calendar, instruments, and feature writers
# ---------------------------------------------------------------------------

def _write_calendar(df: pd.DataFrame) -> dict:
    """Create ``calendars/day.txt`` and return a date→index mapping.

    Parameters
    ----------
    df:
        Full DataFrame with a ``date`` column (datetime64).

    Returns
    -------
    dict
        ``{numpy.datetime64: int}`` mapping every trading date to its
        0-based position in the calendar.
    """
    all_dates = sorted(df["date"].unique())
    date_strings = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in all_dates]

    cal_file = INDIA_DATA_DIR / "calendars" / "day.txt"
    cal_file.parent.mkdir(parents=True, exist_ok=True)
    cal_file.write_text("\n".join(date_strings) + "\n")
    print(f"  Calendar : {cal_file}  ({len(date_strings)} trading days)")

    return {d: i for i, d in enumerate(all_dates)}


def _write_instruments(df: pd.DataFrame, symbols: list[str]) -> None:
    """Create ``instruments/nifty50.txt`` and ``instruments/all.txt``.

    Each line is ``SYMBOL<TAB>start_date<TAB>end_date``.

    Parameters
    ----------
    df:
        Full DataFrame with ``symbol`` and ``date`` columns.
    symbols:
        Sorted list of unique symbols.
    """
    inst_dir = INDIA_DATA_DIR / "instruments"
    inst_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for sym in symbols:
        sym_dates = df.loc[df["symbol"] == sym, "date"]
        start = sym_dates.min().strftime("%Y-%m-%d")
        end = sym_dates.max().strftime("%Y-%m-%d")
        lines.append(f"{sym}\t{start}\t{end}")

    body = "\n".join(lines) + "\n"

    # ``nifty50.txt`` — our named instrument universe
    (inst_dir / "nifty50.txt").write_text(body)
    # ``all.txt`` — catch-all universe required by some Qlib code paths
    (inst_dir / "all.txt").write_text(body)

    print(f"  Instruments : {inst_dir / 'nifty50.txt'}  ({len(symbols)} symbols)")


def _write_features(
    df: pd.DataFrame,
    symbols: list[str],
    date_to_idx: dict,
) -> None:
    """Write per-symbol binary feature files under ``features/<symbol>/``.

    For each symbol we write:
    - OHLCV columns (``open``, ``high``, ``low``, ``close``, ``volume``)
    - ``factor`` — adjustment factor, always 1.0 (data is pre-adjusted by
      Yahoo Finance's ``auto_adjust=True``)
    - ``change`` — daily percentage change of the close price

    Parameters
    ----------
    df:
        Full DataFrame with at least ``date``, ``symbol``, and OHLCV columns.
    symbols:
        Sorted list of unique symbols.
    date_to_idx:
        Calendar date → 0-based index mapping from :func:`_write_calendar`.
    """
    features_dir = INDIA_DATA_DIR / "features"

    for sym in symbols:
        sym_df = df[df["symbol"] == sym].sort_values("date")
        sym_dir = features_dir / sym.lower()
        sym_dir.mkdir(parents=True, exist_ok=True)

        start_index = date_to_idx[sym_df["date"].iloc[0]]

        # ── OHLCV columns ──
        for col in OHLCV_COLUMNS:
            values = sym_df[col].values.astype(np.float32)
            _write_bin(sym_dir / f"{col}.day.bin", start_index, values)

        # ── Factor (adjustment multiplier) ──
        #    Since Yahoo Finance returns pre-adjusted prices, factor is 1.0.
        factor = np.ones(len(sym_df), dtype=np.float32)
        _write_bin(sym_dir / "factor.day.bin", start_index, factor)

        # ── Change (daily % return) ──
        close = sym_df["close"].values.astype(np.float32)
        change = np.empty_like(close)
        change[0] = 0.0
        change[1:] = (close[1:] - close[:-1]) / close[:-1]
        _write_bin(sym_dir / "change.day.bin", start_index, change)

        print(f"    {sym}: {len(sym_df)} days → {sym_dir}")


# ---------------------------------------------------------------------------
# Main conversion pipeline
# ---------------------------------------------------------------------------

def convert_csv_to_qlib() -> Path:
    """Run the full CSV → Qlib binary conversion.

    Reads :data:`INPUT_CSV`, then writes calendar, instruments, and feature
    binaries into :data:`INDIA_DATA_DIR`.

    Returns
    -------
    Path
        The directory that can be passed to ``qlib.init(provider_uri=...)``.
    """
    INDIA_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load raw CSV ──────────────────────────────────────────────────
    df = pd.read_csv(INPUT_CSV)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Raw CSV loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # ── 2. Calendar ──────────────────────────────────────────────────────
    date_to_idx = _write_calendar(df)

    # ── 3. Instruments ───────────────────────────────────────────────────
    symbols = sorted(df["symbol"].unique())
    _write_instruments(df, symbols)

    # ── 4. Feature binaries ──────────────────────────────────────────────
    print("  Writing feature binaries:")
    _write_features(df, symbols, date_to_idx)

    print(f"\nIndia Qlib data ready at: {INDIA_DATA_DIR}")
    return INDIA_DATA_DIR


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def smoke_test(provider_uri: Path) -> pd.DataFrame:
    """Quick sanity check: initialize Qlib with the India data and query it.

    Fetches close, volume, and change for January 2020 to confirm that
    the binary files are readable.

    Parameters
    ----------
    provider_uri:
        Path returned by :func:`convert_csv_to_qlib`.

    Returns
    -------
    pd.DataFrame
        Query result (multi-indexed by instrument & datetime).
    """
    import qlib
    from qlib.constant import REG_US  # REG_US works — trade_unit=1 suits NSE
    from qlib.data import D

    qlib.init(provider_uri=str(provider_uri), region=REG_US)

    instruments = D.instruments("nifty50")
    df = D.features(
        instruments=instruments,
        fields=["$close", "$volume", "$change"],
        start_time="2020-01-01",
        end_time="2020-01-31",
    )
    print("\nSmoke-test query (NIFTY50, Jan 2020):")
    print(df.head(20))
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uri = convert_csv_to_qlib()
    smoke_test(uri)
