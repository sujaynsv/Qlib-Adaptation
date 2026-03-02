"""
Reference — Minimal Alpha158 + LightGBM Workflow (Chinese Market, CSI-300)
==========================================================================

This is the **original Chinese-market template** that ``03_train_model.py``
was adapted from.  It demonstrates Qlib's standard ML pipeline:

    1. Initialize Qlib with Chinese market data.
    2. Build an Alpha158 feature set on the CSI-300 stock universe.
    3. Train a default LightGBM model.
    4. Print test-set predictions.

This file is kept for reference only — it is **not** part of the India
pipeline.  Compare it side-by-side with ``03_train_model.py`` to
see exactly what was changed to support NSE/NIFTY 50.

Usage::

    python qlib_workflow_min.py

Prerequisites:
    Chinese market data must be installed::

        python -m qlib.run.get_data qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn
"""

from __future__ import annotations

from pathlib import Path

import qlib
from qlib.constant import REG_CN
from qlib.contrib.model.gbdt import LGBModel
from qlib.data.dataset import DatasetH
from qlib.utils import init_instance_by_config


def init_qlib() -> None:
    """Initialize Qlib with the Chinese market data directory."""
    provider_uri = str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
    qlib.init(provider_uri=provider_uri, region=REG_CN)


def build_dataset() -> DatasetH:
    """Build an Alpha158 dataset on the CSI-300 universe (2010–2014).

    Returns
    -------
    DatasetH
        Qlib dataset with train/valid/test segments.
    """
    handler_config = {
        "class": "Alpha158",
        "module_path": "qlib.contrib.data.handler",
        "kwargs": {
            "start_time": "2010-01-01",
            "end_time": "2014-12-31",
            "fit_start_time": "2010-01-01",
            "fit_end_time": "2012-12-31",
            "instruments": "csi300",
        },
    }

    handler = init_instance_by_config(handler_config)
    dataset = DatasetH(
        handler=handler,
        segments={
            "train": ("2010-01-01", "2012-12-31"),
            "valid": ("2013-01-01", "2013-12-31"),
            "test":  ("2014-01-01", "2014-12-31"),
        },
    )
    return dataset


def train_model(dataset: DatasetH) -> LGBModel:
    """Train a default LightGBM model on the dataset."""
    model = LGBModel()
    model.fit(dataset)
    return model


def evaluate_model(model: LGBModel, dataset: DatasetH) -> None:
    """Print the first few test-set predictions."""
    preds = model.predict(dataset, segment="test")
    print(preds.head())


def main() -> None:
    """Full pipeline: init → dataset → train → evaluate."""
    init_qlib()
    dataset = build_dataset()
    model = train_model(dataset)
    evaluate_model(model, dataset)


if __name__ == "__main__":
    main()
