import os
import logging
import pandas as pd
import ta

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "..", "data", "data.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "data", "engineered_data.csv")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df.columns = [col.lower() for col in df.columns]

    log.info("Computing base technical indicators …")

    # ── Momentum indicators ───────────────────────────────────────────────────
    df["rsi"] = ta.momentum.RSIIndicator(df["close"]).rsi()

    macd = ta.trend.MACD(df["close"])
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"]   = macd.macd_diff()

    stoch = ta.momentum.StochasticOscillator(df["high"], df["low"], df["close"])
    df["stoch"] = stoch.stoch()

    df["momentum"] = ta.momentum.ROCIndicator(df["close"]).roc()

    # ── Trend indicators ──────────────────────────────────────────────────────
    df["ema_10"] = ta.trend.EMAIndicator(df["close"], window=10).ema_indicator()
    df["sma_10"] = ta.trend.SMAIndicator(df["close"], window=10).sma_indicator()

    # ── Volatility indicators ─────────────────────────────────────────────────
    bb = ta.volatility.BollingerBands(df["close"])
    df["bb_high"] = bb.bollinger_hband()
    df["bb_low"]  = bb.bollinger_lband()
    df["bb_mid"]  = bb.bollinger_mavg()

    df["atr"] = ta.volatility.AverageTrueRange(
        df["high"], df["low"], df["close"]
    ).average_true_range()

    # ── Returns & volume ──────────────────────────────────────────────────────
    df["returns"]       = df["close"].pct_change()
    df["volume_change"] = df["volume"].pct_change()

    log.info("Computing stationary engineered features …")

    # ── NEW: Price-level independent features ─────────────────────────────────

    # Where did close land within the day's range? (0 = at low, 1 = at high)
    df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-9)

    # Normalized daily range — how volatile was today relative to price?
    df["price_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)

    # ATR as % of price — removes absolute price level
    df["atr_pct"] = df["atr"] / (df["close"] + 1e-9)

    # Bollinger Band width — measures volatility squeeze/expansion
    df["bb_width"] = (df["bb_high"] - df["bb_low"]) / (df["bb_mid"] + 1e-9)

    # Where is price within the Bollinger Bands? (0 = at lower, 1 = at upper)
    df["bb_position"] = (df["close"] - df["bb_low"]) / (
        df["bb_high"] - df["bb_low"] + 1e-9
    )

    # EMA vs SMA ratio — trend strength signal
    df["ema_sma_ratio"] = df["ema_10"] / (df["sma_10"] + 1e-9)

    # MACD crossover — did MACD cross signal line this bar? (+1 bullish, -1 bearish, 0 none)
    df["macd_cross"] = 0
    df.loc[
        (df["macd_diff"] > 0) & (df["macd_diff"].shift(1) <= 0), "macd_cross"
    ] = 1
    df.loc[
        (df["macd_diff"] < 0) & (df["macd_diff"].shift(1) >= 0), "macd_cross"
    ] = -1

    # RSI zone flags
    df["rsi_overbought"] = (df["rsi"] > 70).astype(int)
    df["rsi_oversold"]   = (df["rsi"] < 30).astype(int)

    # Volume z-score (20-day rolling) — is today's volume unusual?
    df["volume_zscore"] = (
        df["volume"] - df["volume"].rolling(20).mean()
    ) / (df["volume"].rolling(20).std() + 1e-9)

    # Rolling volatility (10-day std of returns)
    df["volatility_10d"] = df["returns"].rolling(10).std()

    # Multi-day trend context
    df["trend_3d"] = df["returns"].rolling(3).sum()
    df["trend_5d"] = df["returns"].rolling(5).sum()

    # Return lags
    df["r_lag1"] = df["returns"].shift(1)
    df["r_lag2"] = df["returns"].shift(2)
    df["r_lag3"] = df["returns"].shift(3)

    # Volume change lags
    df["v_lag1"] = df["volume_change"].shift(1)
    df["v_lag2"] = df["volume_change"].shift(2)

    # ── Target ────────────────────────────────────────────────────────────────
    # 1 = next day close higher than today, 0 = lower
    df["trend"] = (df["close"].shift(-1) > df["close"]).astype(int)

    # ── Clean up ──────────────────────────────────────────────────────────────
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    log.info(f"Feature engineering complete — {len(df):,} rows, {len(df.columns)} columns")
    return df


def main():
    log.info(f"Reading raw data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    log.info(f"Raw data: {len(df):,} rows")

    df = engineer_features(df)

    # Log class balance
    dist = df["trend"].value_counts().to_dict()
    log.info(f"Class distribution: {dist}")

    # Log feature list (excluding raw prices and target)
    drop_cols = {"open", "high", "low", "close", "volume", "adjclose",
                 "formatted_date", "trend", "d_return"}
    features = [c for c in df.columns if c not in drop_cols]
    log.info(f"Features ({len(features)}): {features}")

    df.to_csv(OUTPUT_PATH, index=False)
    log.info(f"Saved engineered data → {OUTPUT_PATH}")
    print("\nFeature Engineering Completed ✓")


if __name__ == "__main__":
    main()