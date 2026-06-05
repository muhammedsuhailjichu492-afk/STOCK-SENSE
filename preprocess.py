import os
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "..", "data", "engineered_data.csv")
SCALER_PATH = os.path.join(BASE_DIR, "..", "models", "scaler.pkl")

# ── Feature list — stationary, price-level independent ───────────────────────
FEATURES = [
    # Momentum
    "rsi", "macd", "macd_signal", "macd_diff",
    "stoch", "momentum",

    # Trend
    "ema_sma_ratio",

    # Volatility
    "bb_width", "bb_position",
    "atr_pct",
    "volatility_10d",

    # Price structure
    "close_position", "price_range",

    # Signals
    "macd_cross", "rsi_overbought", "rsi_oversold",

    # Volume
    "volume_zscore", "volume_change",
    "v_lag1", "v_lag2",

    # Return context
    "returns",
    "r_lag1", "r_lag2", "r_lag3",
    "trend_3d", "trend_5d",
]

TARGET       = "trend"
TEST_SIZE    = 0.2
SMOTE_RANDOM = 42


# ── Pipeline steps ────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    log.info(f"Loading data from: {path}")
    df = pd.read_csv(path, parse_dates=["formatted_date"])
    df.sort_values("formatted_date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    log.info(
        f"Loaded {len(df):,} rows | "
        f"Date range: {df['formatted_date'].min().date()} → {df['formatted_date'].max().date()}"
    )
    return df


def validate_features(df: pd.DataFrame, features: list) -> None:
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns — run feature_engineering.py first.\n"
            f"Missing: {missing}"
        )
    log.info(f"Feature validation passed — {len(features)} features OK")


def chronological_split(df: pd.DataFrame, test_size: float):
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]
    log.info(
        f"Chronological split → "
        f"Train: {len(train):,} rows "
        f"({train['formatted_date'].min().date()} → {train['formatted_date'].max().date()}) | "
        f"Test: {len(test):,} rows "
        f"({test['formatted_date'].min().date()} → {test['formatted_date'].max().date()})"
    )
    return train, test


def scale_features(X_train: np.ndarray, X_test: np.ndarray):
    log.info("Fitting StandardScaler on training data only …")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)   # transform only — no leakage

    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    log.info(f"Scaler saved → {SCALER_PATH}")
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train: np.ndarray, y_train: np.ndarray):
    before = dict(pd.Series(y_train).value_counts().sort_index())
    log.info(f"Class distribution before SMOTE: {before}")
    sm = SMOTE(random_state=SMOTE_RANDOM)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    after = dict(pd.Series(y_res).value_counts().sort_index())
    log.info(f"Class distribution after  SMOTE: {after}")
    return X_res, y_res


def get_class_weights(y_train: np.ndarray) -> dict:
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    cw = dict(zip(map(int, classes), weights))
    log.info(f"Class weights: {cw}")
    return cw


# ── Public API ────────────────────────────────────────────────────────────────
def preprocess_data(use_smote: bool = False):
    """
    Returns
    -------
    X_train, X_test : np.ndarray  (scaled)
    y_train, y_test : np.ndarray
    class_weights   : dict        {0: w0, 1: w1}
    scaler          : StandardScaler
    """
    df = load_data(DATA_PATH)
    validate_features(df, FEATURES)

    dist = df[TARGET].value_counts().to_dict()
    log.info(f"Overall class distribution: {dist}")

    train_df, test_df = chronological_split(df, TEST_SIZE)

    X_train = train_df[FEATURES].values
    X_test  = test_df[FEATURES].values
    y_train = train_df[TARGET].values
    y_test  = test_df[TARGET].values

    X_train, X_test, scaler = scale_features(X_train, X_test)

    class_weights = get_class_weights(y_train)

    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train)

    log.info(
        f"Pipeline complete — "
        f"X_train: {X_train.shape} | X_test: {X_test.shape} | "
        f"Features: {len(FEATURES)}"
    )
    return X_train, X_test, y_train, y_test, class_weights, scaler


# ── Inference helper ──────────────────────────────────────────────────────────
def load_scaler() -> StandardScaler:
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler not found at {SCALER_PATH}. Run preprocess_data() first."
        )
    return joblib.load(SCALER_PATH)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_weights, scaler = preprocess_data(
        use_smote=False
    )
    print(f"\nReady for training:")
    print(f"  X_train : {X_train.shape}")
    print(f"  X_test  : {X_test.shape}")
    print(f"  Features: {len(FEATURES)}")
    print(f"  Classes : {dict(zip(*np.unique(y_train, return_counts=True)))}")