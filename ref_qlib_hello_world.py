"""
Reference — Minimal Qlib Data Query (Chinese Market)
=====================================================

This is the **original template** we started from before adapting Qlib for
India.  It demonstrates the simplest possible Qlib workflow:

    1. Point Qlib to pre-built Chinese market data (``cn_data``).
    2. Query close prices for a single stock (Shanghai-listed SH600000).

This file is kept for reference only — it is **not** part of the India
pipeline.  See ``01_fetch_data.py`` for the Indian equivalent.

Usage::

    python sample.py

Prerequisites:
    Chinese market data must be installed::

        python -m qlib.run.get_data qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn
"""

from __future__ import annotations

from pathlib import Path

import qlib
from qlib.constant import REG_CN
from qlib.data import D


def main() -> None:
    """Query close prices for a single Chinese stock as a Qlib hello-world."""
    provider_uri = str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
    qlib.init(provider_uri=provider_uri, region=REG_CN)

    df = D.features(
        instruments=["SH600000"],    # Shanghai Pudong Development Bank
        fields=["$close"],
        start_time="2018-01-01",
        end_time="2018-01-10",
    )
    print(df)


if __name__ == "__main__":
    main()
