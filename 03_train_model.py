"""
Step 3 — Train an Alpha158 + LightGBM Model on NIFTY 50 Data
=============================================================

This script is the *model-training* stage of the India Qlib pipeline.
It uses Qlib's built-in **Alpha158** handler to auto-compute 158 technical
alpha factors (moving averages, RSI, MACD, Bollinger Bands, volume ratios,
etc.) from raw OHLCV data, then trains a **LightGBM** gradient-boosted tree
model to predict next-day returns.

**Pipeline**:
    1. Initialize Qlib with our India binary data (``~/.qlib/qlib_data/in_data``).
    2. Build an Alpha158 dataset on the ``nifty50`` instrument universe.
    3. Train a LightGBM model (train/valid/test split).
    4. Generate predictions on the held-out test set.
    5. Evaluate using the **Information Coefficient (IC)** — daily Spearman
       rank correlation between predicted and actual returns.

**Data splits**:
    - Train:  2017-01-01 → 2020-12-31
    - Valid:  2021-01-01 → 2022-12-31
    - Test:   2023-01-01 → 2024-12-31

Usage::

    python 03_train_model.py

Prerequisites:
    Steps 1 & 2 must have been run first to create the data at
    ``~/.qlib/qlib_data/in_data/``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import qlib
from qlib.constant import REG_US
from qlib.utils import init_instance_by_config

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Path to the Qlib binary data produced by ``02_convert_to_qlib.py``.
INDIA_DATA_URI: str = str(Path.home() / ".qlib" / "qlib_data" / "in_data")

#: Qlib dataset configuration — Alpha158 handler on the NIFTY 50 universe.
#: ``fit_start/end`` controls the normalization window; ``segments`` defines
#: the train/valid/test date ranges.
DATASET_CONFIG: dict = {
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": {
            "class": "Alpha158",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": {
                "start_time": "2017-01-01",
                "end_time": "2024-12-31",
                "fit_start_time": "2017-01-01",
                "fit_end_time": "2020-12-31",
                "instruments": "nifty50",
            },
        },
        "segments": {
            "train": ("2017-01-01", "2020-12-31"),
            "valid": ("2021-01-01", "2022-12-31"),
            "test":  ("2023-01-01", "2024-12-31"),
        },
    },
}

#: LightGBM hyper-parameters tuned for NIFTY 50 data.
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
# Core logic
# ---------------------------------------------------------------------------

def init_india_qlib() -> None:
    """Initialize Qlib with the India binary data directory.

    We use ``REG_US`` because Qlib has no ``REG_IN`` constant for India.
    ``REG_US`` sets ``trade_unit=1``, which is compatible with NSE trading.
    """
    qlib.init(provider_uri=INDIA_DATA_URI, region=REG_US)


def train_and_evaluate() -> tuple:
    """Run the full Alpha158 training + IC evaluation pipeline.

    Returns
    -------
    tuple[qlib.contrib.model.gbdt.LGBModel, pd.Series]
        The trained model and prediction Series (multi-indexed by
        instrument/datetime).
    """
    # ── 1. Initialize Qlib ───────────────────────────────────────────────
    init_india_qlib()

    # ── 2. Build Alpha158 dataset ────────────────────────────────────────
    dataset = init_instance_by_config(DATASET_CONFIG)

    # ── 3. Train LightGBM ───────────────────────────────────────────────
    model = init_instance_by_config(MODEL_CONFIG)
    model.fit(dataset)

    # ── 4. Predict on the test segment ───────────────────────────────────
    pred_series = model.predict(dataset, segment="test")
    print("\n=== NIFTY 50 Predictions (test set sample) ===")
    print(pred_series.head(20))
    print(f"\nPrediction stats:\n{pred_series.describe()}")

    # ── 5. Evaluate — daily Information Coefficient (IC) ─────────────────
    _evaluate_ic(dataset, pred_series)

    return model, pred_series


def _evaluate_ic(dataset, pred_series: pd.Series) -> None:
    """Compute and print the daily Information Coefficient (IC).

    IC is the Spearman rank correlation between predicted scores and actual
    next-day returns, computed per trading day.  A positive mean IC indicates
    that the model's ranking of stocks has predictive value.

    Metrics printed:
        - **Mean IC** — average daily rank correlation (>0.03 is decent)
        - **Std IC** — stability of the signal
        - **ICIR** — IC / Std(IC), the "Sharpe ratio" of the IC
        - **IC > 0** — fraction of days where the model's ranking is correct

    Parameters
    ----------
    dataset:
        The Qlib ``DatasetH`` instance (used to retrieve labels).
    pred_series:
        Prediction Series from the model, indexed by (instrument, datetime).
    """
    label_df = dataset.prepare("test", col_set="label", data_key="learn")
    combined = pd.DataFrame({
        "pred": pred_series,
        "label": label_df.iloc[:, 0],
    })

    # Spearman rank correlation per trading day
    ic_per_day = combined.groupby("datetime").apply(
        lambda g: g["pred"].corr(g["label"], method="spearman")
        if len(g) > 2
        else float("nan")
    ).dropna()

    print("\n=== Daily Information Coefficient (IC) ===")
    print(f"  Mean IC : {ic_per_day.mean():.4f}")
    print(f"  Std IC  : {ic_per_day.std():.4f}")
    if ic_per_day.std() > 0:
        print(f"  ICIR    : {ic_per_day.mean() / ic_per_day.std():.4f}")
    else:
        print("  ICIR    : N/A")
    print(f"  IC > 0  : {(ic_per_day > 0).mean():.1%}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model, predictions = train_and_evaluate()
