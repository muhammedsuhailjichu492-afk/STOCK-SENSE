# 📈 Stock Sense

An ANN-powered S&P 500 trend prediction dashboard built with Streamlit and Plotly. Stock Sense combines a trained neural network with a suite of technical indicators to generate next-day directional signals (UP / DOWN) for the S&P 500.

---

## Features

- **Next-day prediction signal** — UP / DOWN classification with model confidence score and a rolling 5-prediction streak display
- **Interactive price chart** — candlestick-style close price with optional overlays: Bollinger Bands, EMA 10, SMA 10, and buy/sell prediction markers
- **Technical indicator panels** — RSI, MACD with histogram, Volume (color-coded by return direction)
- **Stochastic Oscillator** — with overbought (80) / oversold (20) zones
- **Prediction confidence timeline** — probability curve over the selected date range with an adjustable threshold line
- **Technical indicator distributions** — histograms for RSI, Momentum, and Bollinger Band Width
- **Model training history** — loss and accuracy curves across epochs (requires a saved training log)
- **Model metadata viewer** — accuracy, ROC-AUC, epochs, batch size, learning rate, and full JSON inspector
- **Raw data preview** — last 50 rows with key columns including model probability and prediction

---

## How It Works

Stock Sense is a four-stage pipeline: **data collection → feature engineering → model training → live inference in the dashboard.**

```
Yahoo Finance (^GSPC)
        │
        ▼
 fetch_data.py          ← downloads raw OHLCV, 2018–2024
        │  raw_data.csv
        ▼
 feature_engineering.py ← computes 26 technical indicators + target label
        │  engineered_data.csv
        ▼
 train_model.py         ← chronological 70/15/15 split, trains ANN
        │  stock_model_best.keras  scaler.pkl  metadata_*.json
        ▼
 app.py (Streamlit)     ← loads artefacts, runs inference, renders dashboard
```

### Stage 1 — Data Collection (`fetch_data.py`)

`yfinance` downloads daily S&P 500 OHLCV (Open, High, Low, Close, Volume) for the ticker `^GSPC` covering **1 January 2018 – 31 December 2024** (~1,760 trading days). The result is written to `data/raw_data.csv`. An internet connection is required for this step only.

### Stage 2 — Feature Engineering (`feature_engineering.py`)

`raw_data.csv` is transformed into `data/engineered_data.csv` using the `ta` library. All features are designed to be **price-level independent** so the model generalises across different market regimes rather than memorising absolute price levels.

**Momentum indicators**

| Column | How it is computed |
|---|---|
| `rsi` | 14-period Relative Strength Index on `close` |
| `macd` | MACD line (12/26 EMA difference) |
| `macd_signal` | 9-period EMA of the MACD line |
| `macd_diff` | MACD line minus signal line (histogram) |
| `stoch` | Stochastic Oscillator `%K` using `high`, `low`, `close` |
| `momentum` | Rate of Change (ROC) on `close` |

**Trend indicators**

| Column | How it is computed |
|---|---|
| `ema_10` | 10-period Exponential Moving Average (kept for charting) |
| `sma_10` | 10-period Simple Moving Average (kept for charting) |
| `ema_sma_ratio` | `ema_10 / sma_10` — positive trend when > 1 |
| `trend_3d` | 3-day rolling sum of daily returns |
| `trend_5d` | 5-day rolling sum of daily returns |

**Volatility indicators**

| Column | How it is computed |
|---|---|
| `bb_high / bb_low / bb_mid` | Bollinger Bands on `close` (kept for charting) |
| `bb_width` | `(bb_high − bb_low) / bb_mid` — squeeze = low, expansion = high |
| `bb_position` | `(close − bb_low) / (bb_high − bb_low)` — 0 at lower band, 1 at upper |
| `atr_pct` | `atr / close` — Average True Range normalised to price level |
| `volatility_10d` | 10-day rolling standard deviation of daily returns |

**Price structure**

| Column | How it is computed |
|---|---|
| `close_position` | `(close − low) / (high − low)` — where close landed in today's range |
| `price_range` | `(high − low) / close` — normalised daily range |

**Signal flags**

| Column | How it is computed |
|---|---|
| `macd_cross` | `+1` when `macd_diff` crosses above 0 (bullish), `−1` when it crosses below (bearish), `0` otherwise |
| `rsi_overbought` | `1` if `rsi > 70`, else `0` |
| `rsi_oversold` | `1` if `rsi < 30`, else `0` |

**Volume features**

| Column | How it is computed |
|---|---|
| `volume_change` | Day-over-day % change in volume |
| `volume_zscore` | `(volume − 20d mean) / 20d std` — flags unusually high or low volume days |
| `v_lag1` | `volume_change` shifted 1 day |
| `v_lag2` | `volume_change` shifted 2 days |

**Return lags**

| Column | How it is computed |
|---|---|
| `returns` | Daily % change of `close` |
| `r_lag1` | `returns` shifted 1 day |
| `r_lag2` | `returns` shifted 2 days |
| `r_lag3` | `returns` shifted 3 days |

**Target label**

```
trend = 1   if  close[t+1] > close[t]   →  next day UP
trend = 0   otherwise                   →  next day DOWN or flat
```

**Data cleanup**

After all features and the target are computed, a `dropna()` pass removes any rows that contain `NaN`. These arise from three sources:

- **Rolling windows** — indicators like `volatility_10d` (10-day window) and `volume_zscore` (20-day window) cannot produce a value for the first N rows of the dataset. The 20-day `volume_zscore` window is the widest, so approximately the first 20 rows are removed.
- **Lag columns** — `r_lag1/2/3` and `v_lag1/2` shift values forward by up to 3 days, producing `NaN` in the earliest rows.
- **Target label** — `trend` is derived from `close[t+1]`, so the very last row has no next-day close and is dropped.

The index is then reset so rows are numbered consecutively from 0 before the file is saved.

### Stage 3 — Data Split & Model Training (`train_model.py`)

Because financial data is time-ordered, the dataset is split **chronologically** — no shuffling — so the model never trains on data from the future.

```
Total: ~1,759 rows  (2018-01-02 → 2024-12-31)
│
├─ Train       70%  rows    0–1,230   ≈ 2018 – mid 2022
├─ Validation  15%  rows 1,231–1,494  ≈ mid 2022 – mid 2023
└─ Test        15%  rows 1,495–1,759  ≈ mid 2023 – end 2024
```


The `StandardScaler` is **fitted on the training split only**, then applied identically to validation, test, and dashboard inference. This prevents leakage of future distribution statistics into the training process. The fitted scaler is saved to `models/scaler.pkl`.

The ANN is trained with early stopping monitored on `val_loss`, and the best-performing checkpoint is saved to `models/stock_model_best.keras`. Per-epoch train/val loss and accuracy are logged to `logs/training_log_*.csv` and visualised in the dashboard's Training History panel.

### Stage 4 — Dashboard Inference (`app.py`)

At runtime, `app.py`:

1. Loads `engineered_data.csv` and filters it to the sidebar date range
2. Loads `stock_model_best.keras` and the pre-fitted `scaler.pkl`
3. Scales the 26 feature columns using the saved scaler (no re-fitting ever occurs)
4. Calls `model.predict()` to produce a probability score (0–1) per trading day
5. Applies the user-controlled threshold (default 0.50) → probability > threshold = **UP**, otherwise **DOWN**
6. Renders prediction signal, confidence score, 5-day streak, all chart panels, and model metadata

The probability score represents how confident the model is that the **next trading day closes higher**. Raising the threshold above 0.50 requires stronger conviction before signalling UP, reducing false positives at the cost of missing some genuine up-days.

---

## Project Structure

```
.
├── app.py                        # Streamlit dashboard
├── requirements.txt              # Python dependencies
├── data/
│   ├── raw_data.csv              # Raw OHLCV from Yahoo Finance (generated)
│   └── engineered_data.csv       # Feature-engineered dataset (generated)
├── models/
│   ├── stock_model_best.keras    # Trained Keras model (generated)
│   ├── scaler.pkl                # Fitted scikit-learn scaler (generated)
│   └── metadata_*.json           # Training metadata (generated)
├── logs/
│   └── training_log_*.csv        # Epoch-level training history (generated)
└── training/
    ├── fetch_data.py             # Downloads raw S&P 500 OHLCV from Yahoo Finance
    ├── feature_engineering.py    # Builds engineered_data.csv from raw_data.csv
    ├── train_model.py            # Trains the ANN and saves all model artefacts
    └── visualize.py              # Offline training result plots
```

> All files under `data/`, `models/`, and `logs/` are **generated locally** and are not committed to the repository. Run the pipeline steps in order to create them.

---

## Installation

**1. Create and activate a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

---

## Usage

### Step 0 — Fetch Raw Data from Yahoo Finance

```bash
python training/fetch_data.py
```

Downloads `^GSPC` daily OHLCV for 2018–2024 and saves to `data/raw_data.csv`. Edit `START` / `END` at the top of the script to change the date range.

**Reference implementation (`training/fetch_data.py`):**

```python
import yfinance as yf
import os

TICKER = "^GSPC"
START  = "2018-01-01"
END    = "2024-12-31"
OUT    = "data/raw_data.csv"

os.makedirs("data", exist_ok=True)
df = yf.download(TICKER, start=START, end=END, auto_adjust=True)
df.index.name = "formatted_date"
df.columns = [c.lower() for c in df.columns]   # open, high, low, close, volume
df.to_csv(OUT)
print(f"Saved {len(df)} rows → {OUT}")
```

### Step 1 — Feature Engineering

```bash
python training/feature_engineering.py
```

Reads `data/raw_data.csv`, computes all 26 technical indicators and the binary `target` label, and writes `data/engineered_data.csv`.

### Step 2 — Train the Model

```bash
python training/train_model.py
```

Runs the chronological 70 / 15 / 15 split, fits the scaler on the training portion, trains the ANN with early stopping, and saves:

| Output file | Description |
|---|---|
| `models/stock_model_best.keras` | Best model checkpoint (lowest `val_loss`) |
| `models/scaler.pkl` | Fitted `StandardScaler` — used at inference time |
| `models/metadata_*.json` | Accuracy, ROC-AUC, hyperconfig, timestamp |
| `logs/training_log_*.csv` | Per-epoch train/val loss and accuracy |

### Step 3 — Visualize Training Results *(optional)*

```bash
python training/visualize.py
```

Generates offline plots from the saved training log.

### Step 4 — Launch the Dashboard

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Sidebar Controls

| Control | Description |
|---|---|
| Date Range | Filter the chart and predictions to a specific period |
| Bollinger Bands | Toggle BB High / Mid / Low overlays |
| EMA 10 | Toggle 10-period Exponential Moving Average |
| SMA 10 | Toggle 10-period Simple Moving Average |
| Volume | Toggle the volume bar panel |
| Prediction Threshold | Adjust the probability cutoff for UP vs DOWN (default 0.50) |

---

## Quick-Start Summary

```bash
pip install -r requirements.txt          # install dependencies
python training/feature_engineering.py  # compute 26 features + target
python training/train_model.py           # train model, save artefacts
python -m streamlit run app.py           # launch dashboard
```

---

## Model & Features

The model is a feedforward Artificial Neural Network (ANN) trained to classify whether the next trading day will close higher (UP = 1) or lower (DOWN = 0).

### Input Features (26 total)

| Category | Features |
|---|---|
| Momentum | `rsi`, `macd`, `macd_signal`, `macd_diff`, `stoch`, `momentum` |
| Trend | `ema_sma_ratio`, `trend_3d`, `trend_5d` |
| Volatility | `bb_width`, `bb_position`, `atr_pct`, `volatility_10d` |
| Price structure | `close_position`, `price_range` |
| Signals | `macd_cross`, `rsi_overbought`, `rsi_oversold` |
| Volume | `volume_zscore`, `volume_change`, `v_lag1`, `v_lag2` |
| Returns | `returns`, `r_lag1`, `r_lag2`, `r_lag3` |

---

## Data

`data/engineered_data.csv` is generated locally by running Steps 0 → 1 above. The file must contain:

- `formatted_date` — parseable date column
- `close` — closing price
- All 26 feature columns listed above

Raw source: **Yahoo Finance** (`^GSPC`, 2018–2024). Internet is only needed for the one-time `fetch_data.py` download.

---

## Requirements

Key dependencies (see `requirements.txt` for pinned versions):

- Python 3.9+
- `streamlit >= 1.57`
- `tensorflow >= 2.21`
- `scikit-learn >= 1.8`
- `pandas`, `numpy`, `plotly`
- `joblib`, `yfinance`, `ta`

---

## Disclaimer

Stock Sense is a research and educational tool. Predictions are generated by a machine learning model and do not constitute financial advice. Past model performance is not indicative of future market behaviour. Always do your own research before making any investment decisions.
