"""
Step 4 — Full Backtest: Train → Predict → Simulate Trading on NIFTY 50
=======================================================================

This is the **end-to-end pipeline** that combines model training with a
realistic portfolio backtest using Qlib's built-in backtesting engine.

**Pipeline overview**:
    1. Train an Alpha158 + LightGBM model (same approach as Step 3).
    2. Generate return predictions for the test period (2023–2024).
    3. Feed predictions into a **TopkDropout** trading strategy.
    4. Run a simulated backtest with Indian-market-realistic parameters:
       - ₹10 crore starting capital
       - 0.05% brokerage (buy & sell),  ₹20 minimum
       - 10% daily circuit-breaker limits (matching NSE rules)
    5. Compute risk/return analytics (Sharpe, drawdown, etc.).
    6. Save portfolio report and predictions to CSV.

**Trading strategy — TopkDropout**:
    Each rebalance day, hold the top-10 stocks ranked by predicted return.
    Drop the worst 5 holdings and replace them — this limits turnover while
    keeping the portfolio tilted toward the strongest signals.

**Benchmark**:
    Qlib's default benchmark (``SH000300``, the CSI-300 index) does not exist
    in our India data.  We construct an **equal-weight NIFTY 50 benchmark**
    by averaging daily returns across all constituents.

**Data splits** (shifted 1 year later vs. Step 3 for a larger train window):
    - Train:  2017-01-01 → 2021-12-31
    - Valid:  2022-01-01 → 2022-12-31
    - Test:   2023-01-01 → 2024-12-31

**Outputs** (in ``results/``):
    - ``results/backtest_report.csv`` — daily portfolio metrics
    - ``results/predictions.csv`` — per-stock predicted scores

Usage::

    python 04_backtest.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import qlib
from qlib.backtest import backtest as qlib_backtest
from qlib.constant import REG_US
from qlib.contrib.evaluate import risk_analysis
from qlib.data import D
from qlib.utils import init_instance_by_config

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Qlib binary data directory (created by ``02_convert_to_qlib.py``).
INDIA_DATA_URI: str = str(Path.home() / ".qlib" / "qlib_data" / "in_data")

#: Test-period date range (also used for the backtest window & benchmark).
TEST_START: str = "2023-01-01"
TEST_END: str = "2024-12-31"

#: Output file paths (all results go into ``results/``).
RESULTS_DIR: Path = Path("results")
OUTPUT_BACKTEST_CSV: Path = RESULTS_DIR / "backtest_report.csv"
OUTPUT_PREDICTIONS_CSV: Path = RESULTS_DIR / "predictions.csv"

# ── Qlib config dicts ────────────────────────────────────────────────────

DATASET_CONFIG: dict = {
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": {
            "class": "Alpha158",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": {
                "start_time": "2017-01-01",
                "end_time": TEST_END,
                "fit_start_time": "2017-01-01",
                "fit_end_time": "2021-12-31",
                "instruments": "nifty50",
            },
        },
        "segments": {
            "train": ("2017-01-01", "2021-12-31"),
            "valid": ("2022-01-01", "2022-12-31"),
            "test":  (TEST_START,   TEST_END),
        },
    },
}

MODEL_CONFIG: dict = {
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "colsample_bytree": 0.8879,
        "learning_rate": 0.05,
        "subsample": 0.8789,
        "lambda_l1": 10.0,
        "lambda_l2": 20.0,
        "max_depth": 6,
        "num_leaves": 64,
        "num_threads": 4,
        "num_boost_round": 500,
        "early_stopping_rounds": 50,
    },
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def init_india_qlib() -> None:
    """Initialize Qlib with the India binary data (``REG_US`` for trade_unit=1)."""
    qlib.init(provider_uri=INDIA_DATA_URI, region=REG_US)


def _build_nifty50_benchmark() -> pd.Series:
    """Build an equal-weight NIFTY 50 benchmark return series.

    Since Qlib's default Chinese benchmark (``SH000300``) doesn't exist in
    our India data, we compute one from scratch:
        daily_benchmark = mean of (close / prev_close - 1) across all stocks

    Returns
    -------
    pd.Series
        Daily benchmark returns indexed by datetime.
    """
    bench_df = D.features(
        instruments=D.instruments("nifty50"),
        fields=["$close/Ref($close,1)-1"],     # Qlib expression: daily return
        start_time=TEST_START,
        end_time=TEST_END,
    )
    # Average across all instruments for each day → equal-weight benchmark
    bench_series = bench_df.groupby("datetime").mean().iloc[:, 0].fillna(0)
    return bench_series


def _extract_report_df(portfolio_metric_dict: dict) -> pd.DataFrame:
    """Safely extract the report DataFrame from Qlib's backtest output.

    Qlib can key portfolio metrics by ``"1day"``, ``"day"``, or other labels
    depending on the version.  The value may be a DataFrame or a tuple of
    ``(report_df, positions_dict)``.

    Parameters
    ----------
    portfolio_metric_dict:
        The first return value from ``qlib.backtest.backtest()``.

    Returns
    -------
    pd.DataFrame
        Daily portfolio report with at least a ``return`` column.
    """
    # Try common key names in order of likelihood
    for key in ("1day", "day"):
        if key in portfolio_metric_dict:
            raw = portfolio_metric_dict[key]
            break
    else:
        # Fall back to whichever key exists
        first_key = next(iter(portfolio_metric_dict))
        raw = portfolio_metric_dict[first_key]
        print(f"  [INFO] Using portfolio metric key: {first_key}")

    # Qlib sometimes wraps the report in a tuple: (report_df, positions)
    if isinstance(raw, (list, tuple)):
        return raw[0]
    return raw


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def nifty50_full_pipeline() -> pd.DataFrame:
    """Train a model, run a backtest, and print risk analysis.

    Returns
    -------
    pd.DataFrame
        Risk-analysis summary (annualized return, Sharpe, max drawdown, etc.)
    """
    init_india_qlib()

    # ── 1. Build dataset & train model ───────────────────────────────────
    print("Building Alpha158 dataset...")
    dataset = init_instance_by_config(DATASET_CONFIG)

    print("Training LightGBM model...")
    model = init_instance_by_config(MODEL_CONFIG)
    model.fit(dataset)

    # ── 2. Generate predictions ──────────────────────────────────────────
    pred_series = model.predict(dataset, segment="test")
    print(f"Predictions ready: {pred_series.shape}")

    # ── 3. Configure trading strategy ────────────────────────────────────
    #    TopkDropout: hold top-10 stocks by predicted score each day,
    #    dropping the worst 5 holdings per rebalance.
    strategy_config = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy.signal_strategy",
        "kwargs": {
            "signal": pred_series,
            "topk": 10,
            "n_drop": 5,
        },
    }

    # ── 4. Configure executor (daily simulator) ──────────────────────────
    executor_config = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {
            "time_per_step": "day",
            "generate_portfolio_metrics": True,
        },
    }

    # ── 5. Build benchmark & run backtest ────────────────────────────────
    print("Building equal-weight NIFTY 50 benchmark...")
    bench_series = _build_nifty50_benchmark()

    backtest_config = {
        "start_time": TEST_START,
        "end_time": TEST_END,
        "account": 100_000_000,         # ₹10 crore starting capital
        "benchmark": bench_series,
        "exchange_kwargs": {
            "limit_threshold": 0.10,    # 10% daily circuit-breaker (NSE rule)
            "deal_price": "close",
            "open_cost": 0.0005,        # 0.05% brokerage on buys
            "close_cost": 0.0005,       # 0.05% brokerage on sells
            "min_cost": 20,             # ₹20 minimum brokerage per trade
        },
    }

    print("Running backtest (2023-2024)...")
    portfolio_metric_dict, indicator_dict = qlib_backtest(
        strategy=strategy_config,
        executor=executor_config,
        **backtest_config,
    )

    # ── 6. Risk analysis ─────────────────────────────────────────────────
    report_df = _extract_report_df(portfolio_metric_dict)
    analysis = risk_analysis(report_df["return"])

    print("\n=== NIFTY 50 Alpha158 Backtest Results (2023–2024) ===")
    print(analysis)

    # ── 7. Save results ──────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(OUTPUT_BACKTEST_CSV)
    pred_series.to_csv(OUTPUT_PREDICTIONS_CSV)
    print(f"\nResults saved:")
    print(f"  Portfolio  → {OUTPUT_BACKTEST_CSV}")
    print(f"  Predictions → {OUTPUT_PREDICTIONS_CSV}")

    return analysis


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = nifty50_full_pipeline()
