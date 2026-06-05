
import os
import json
import logging
import numpy as np
import joblib
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
)
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from preprocess import preprocess_data

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "..", "models")
LOGS_DIR    = os.path.join(BASE_DIR, "..", "logs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

RUN_ID      = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_PATH  = os.path.join(MODELS_DIR, f"stock_model_{RUN_ID}.keras")
BEST_PATH   = os.path.join(MODELS_DIR, "stock_model_best.keras")
CSV_LOG     = os.path.join(LOGS_DIR,   f"training_log_{RUN_ID}.csv")
META_PATH   = os.path.join(MODELS_DIR, f"metadata_{RUN_ID}.json")

# ── Hyperparameters ───────────────────────────────────────────────────────────
CONFIG = {
    "use_smote"    : False,   # True → SMOTE oversampling; False → class_weight
    "epochs"       : 100,
    "batch_size"   : 32,
    "learning_rate": 1e-3,
    "dropout_rate" : 0.3,
    "patience_es"  : 10,      # EarlyStopping patience
    "patience_lr"  : 5,       # ReduceLROnPlateau patience
    "lr_factor"    : 0.5,     # LR reduction factor
    "layers"       : [128, 64, 32],
}


# ── Model Definition ──────────────────────────────────────────────────────────
def build_model(input_dim: int, config: dict) -> Sequential:
    model = Sequential(name="StockANN")
    first = True
    for units in config["layers"]:
        if first:
            model.add(Dense(units, activation="relu", input_shape=(input_dim,)))
            first = False
        else:
            model.add(Dense(units, activation="relu"))
        model.add(BatchNormalization())
        model.add(Dropout(config["dropout_rate"]))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=Adam(learning_rate=config["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Callbacks ─────────────────────────────────────────────────────────────────
def build_callbacks():
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=CONFIG["patience_es"],
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=BEST_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=CONFIG["lr_factor"],
            patience=CONFIG["patience_lr"],
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(CSV_LOG, append=False),
    ]


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test):
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, y_prob)
    report  = classification_report(y_test, y_pred, output_dict=True)
    cm      = confusion_matrix(y_test, y_pred)

    log.info(f"\n{'='*50}")
    log.info(f"  Loss        : {loss:.4f}")
    log.info(f"  Accuracy    : {accuracy:.4f}")
    log.info(f"  ROC-AUC     : {roc_auc:.4f}")
    log.info(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")
    log.info(f"  Confusion Matrix:\n{cm}")
    log.info(f"{'='*50}\n")

    return {
        "loss"         : round(float(loss), 4),
        "accuracy"     : round(float(accuracy), 4),
        "roc_auc"      : round(float(roc_auc), 4),
        "precision_0"  : round(report["0"]["precision"], 4),
        "recall_0"     : round(report["0"]["recall"], 4),
        "precision_1"  : round(report["1"]["precision"], 4),
        "recall_1"     : round(report["1"]["recall"], 4),
        "confusion_matrix": cm.tolist(),
    }


# ── Save Metadata ─────────────────────────────────────────────────────────────
def save_metadata(metrics: dict, history):
    meta = {
        "run_id"       : RUN_ID,
        "config"       : CONFIG,
        "metrics"      : metrics,
        "epochs_trained": len(history.history["loss"]),
        "model_path"   : MODEL_PATH,
        "best_path"    : BEST_PATH,
        "csv_log"      : CSV_LOG,
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Metadata saved → {META_PATH}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info(f"{'='*50}")
    log.info(f"  STOCK SENSE — Training Run: {RUN_ID}")
    log.info(f"{'='*50}")

    # 1. Load data
    X_train, X_test, y_train, y_test, class_weights, scaler = preprocess_data(
        use_smote=CONFIG["use_smote"]
    )

    # 2. Build model
    model = build_model(input_dim=X_train.shape[1], config=CONFIG)
    model.summary(print_fn=log.info)

    # 3. Train
    fit_kwargs = dict(
        x               = X_train,
        y               = y_train,
        validation_data = (X_test, y_test),
        epochs          = CONFIG["epochs"],
        batch_size      = CONFIG["batch_size"],
        callbacks       = build_callbacks(),
        verbose         = 1,
    )
    if not CONFIG["use_smote"]:
        fit_kwargs["class_weight"] = class_weights
        log.info("Using class_weight to handle imbalance")
    else:
        log.info("Using SMOTE oversampling (class_weight disabled)")

    log.info("Starting training …")
    history = model.fit(**fit_kwargs)

    # 4. Evaluate
    metrics = evaluate(model, X_test, y_test)

    # 5. Save
    model.save(MODEL_PATH)
    log.info(f"Final model saved → {MODEL_PATH}")
    log.info(f"Best model saved  → {BEST_PATH}")
    log.info(f"Training log      → {CSV_LOG}")

    save_metadata(metrics, history)
    log.info("All done.")


if __name__ == "__main__":
    main()