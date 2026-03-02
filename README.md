# Qlib India — NIFTY 50 Quantitative Trading Pipeline

An adaptation of [Microsoft's Qlib](https://github.com/microsoft/qlib) — an
AI-driven quantitative investment platform — to work with **Indian stock market
data (NSE / NIFTY 50)** using Yahoo Finance as the data source.

Qlib ships with built-in support for Chinese (CSI-300) and US markets only.
This project bridges the gap by:

1. **Fetching** NIFTY 50 OHLCV data via Yahoo Finance.
2. **Converting** it into Qlib's proprietary binary on-disk format.
3. **Training** a LightGBM model on 158 auto-generated technical alpha factors.
4. **Backtesting** a realistic trading strategy with Indian market parameters.

---

## Pipeline Overview

```
┌──────────────────────────┐
│  Step 1: Data Fetching   │  01_fetch_data.py
│  Yahoo Finance → CSV     │  Output: results/nse_nifty50.csv
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Step 2: Data Conversion │  02_convert_to_qlib.py
│  CSV → Qlib binary       │  Output: ~/.qlib/qlib_data/in_data/
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Step 3: Model Training  │  03_train_model.py
│  Alpha158 + LightGBM     │  (train → predict → IC eval)
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Step 4: Full Backtest   │  04_backtest.py
│  Train → Strategy → P&L  │  Output: results/backtest_report.csv
└──────────────────────────┘
```

---

## Quick Start

### Prerequisites

```bash
pip install qlib yfinance lightgbm pandas numpy
```

### Run the full pipeline

```bash
# Step 1 — Download NIFTY 50 data from Yahoo Finance
python 01_fetch_data.py

# Step 2 — Convert CSV to Qlib binary format
python 02_convert_to_qlib.py

# Step 3 — Train Alpha158 model & evaluate IC (optional, standalone)
python 03_train_model.py

# Step 4 — Full end-to-end backtest
python 04_backtest.py
```

---

## File Descriptions

### India Pipeline (run these in order)

| File | Purpose |
|------|---------|
| `01_fetch_data.py` | **Step 1.** Downloads daily OHLCV data for 50 NIFTY 50 stocks from Yahoo Finance (`.NS` suffix tickers). Outputs `results/nse_nifty50.csv`. |
| `02_convert_to_qlib.py` | **Step 2.** Converts the CSV into Qlib's binary on-disk format (calendars, instruments, per-symbol `.day.bin` feature files). Writes to `~/.qlib/qlib_data/in_data/`. |
| `03_train_model.py` | **Step 3.** Builds an Alpha158 dataset (158 technical factors from OHLCV), trains a LightGBM model, and evaluates using daily Information Coefficient (IC). |
| `04_backtest.py` | **Step 4.** Full pipeline: trains the model, runs a simulated backtest with TopkDropout strategy, computes risk analytics (Sharpe, max drawdown, etc.). |

### Reference Files (Chinese market originals)

| File | Purpose |
|------|---------|
| `ref_qlib_hello_world.py` | Minimal Qlib "hello world" — queries a single Chinese stock. Kept as the starting-point reference. |
| `ref_csi300_workflow.py` | Standard Alpha158 + LightGBM workflow on CSI-300. This is the template we adapted for India. |

### Output Files (in `results/`)

| File | Contents |
|------|----------|
| `results/nse_nifty50.csv` | Raw OHLCV data for 50 stocks (from Step 1) |
| `results/backtest_report.csv` | Daily portfolio metrics: returns, turnover, costs, benchmark (from Step 4) |
| `results/predictions.csv` | Per-stock predicted return scores (from Step 4) |

---

## Key Design Decisions

### Why Yahoo Finance?
Qlib has no built-in NSE data provider. Yahoo Finance is the most accessible
free source of Indian stock data.  NSE tickers use the `.NS` suffix (e.g.,
`RELIANCE.NS`).  We use `yfinance`'s `auto_adjust=True` to get
dividend/split-adjusted prices.

### Why `REG_US` instead of `REG_IN`?
Qlib has no `REG_IN` (India region) constant. We use `REG_US` because its
default `trade_unit=1` is compatible with NSE (no fractional shares). The
region constant primarily controls trade-unit logic and default benchmarks —
both of which we override anyway.

### Qlib Binary Format
Qlib stores data as memory-mapped float32 arrays for fast feature
engineering. Each `.day.bin` file starts with the calendar start-index
(float32), followed by contiguous feature values. The converter
(`qlib_india_converter.py`) replicates this exact format.

### Custom Benchmark
Qlib's default benchmark (`SH000300` — the CSI-300 index) doesn't exist in
our India data. We construct an equal-weight NIFTY 50 benchmark by averaging
daily returns across all 50 constituents.

### Indian Market Parameters
The backtest uses realistic NSE parameters:
- **Starting capital:** ₹10 crore (100 million INR)
- **Brokerage:** 0.05% each way, ₹20 minimum per trade
- **Circuit breaker:** 10% daily price limit (matching NSE rules)

---

## Data Splits

| Segment | Step 3 (Standalone) | Step 4 (Full Backtest) |
|---------|---------------------|------------------------|
| Train   | 2017–2020           | 2017–2021              |
| Valid   | 2021–2022           | 2022                   |
| Test    | 2023–2024           | 2023–2024              |

---

## Project Structure

```
Qlib/
├── README.md                        ← This file
├── 01_fetch_data.py                 ← Step 1: Yahoo Finance data fetcher
├── 02_convert_to_qlib.py            ← Step 2: CSV → Qlib binary converter
├── 03_train_model.py                ← Step 3: Model training + IC evaluation
├── 04_backtest.py                   ← Step 4: Full backtest pipeline
├── ref_qlib_hello_world.py          ← Reference: Qlib hello-world (China)
├── ref_csi300_workflow.py           ← Reference: CSI-300 workflow (China)
├── results/                         ← All generated outputs (gitignored)
│   ├── nse_nifty50.csv              ← Raw OHLCV data (output of Step 1)
│   ├── backtest_report.csv          ← Backtest results (output of Step 4)
│   └── predictions.csv              ← Model predictions (output of Step 4)
└── mlruns/                          ← MLflow tracking (auto-generated, gitignored)
```
# Qlib-Adaptation
