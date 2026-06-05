import os
import glob
import json
import logging
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # no GUI
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
    accuracy_score,
    f1_score,
    roc_auc_score
)

from preprocess import preprocess_data

# ── Logging ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# ── Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

OUTPUT_DIR = os.path.join(BASE_DIR, "..", "OUTPUTS")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Helpers ─────────────────────────────────────────────
def find_latest(pattern):
    files = glob.glob(pattern)
    return max(files, key=os.path.getmtime) if files else None


def save_plot(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved → {name}")


# ── Load Model ──────────────────────────────────────────
model_path = find_latest(os.path.join(MODELS_DIR, "stock_model*.keras"))
if not model_path:
    raise FileNotFoundError("No trained model found in models/")
model = load_model(model_path)

log.info(f"Loaded model: {model_path}")


# ── Load Data ───────────────────────────────────────────
log.info("Loading dataset via preprocess...")

X_train, X_test, y_train, y_test, _, _ = preprocess_data()


# ── Predictions ─────────────────────────────────────────
y_prob = model.predict(X_test, verbose=0).flatten()
y_pred = (y_prob > 0.5).astype(int)


# ── 1. Confusion Matrix ─────────────────────────────────
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
save_plot("confusion_matrix.png")


# ── 2. ROC Curve ────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], "--")
plt.title("ROC Curve")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.legend()
save_plot("roc_curve.png")


# ── 3. Prediction Distribution ──────────────────────────
plt.figure()
plt.hist(y_prob[y_test == 0], bins=30, alpha=0.6, label="DOWN")
plt.hist(y_prob[y_test == 1], bins=30, alpha=0.6, label="UP")
plt.legend()
plt.title("Prediction Distribution")
save_plot("prediction_distribution.png")


# ── 4. Summary Metrics ──────────────────────────────────
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)

summary = {
    "accuracy": float(acc),
    "f1_score": float(f1),
    "roc_auc": float(roc),
}

with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
    json.dump(summary, f, indent=4)

log.info("Saved metrics.json")


# ── 5. Classification Report ────────────────────────────
report = classification_report(y_test, y_pred)
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

log.info("Saved classification_report.txt")


# ── DONE ────────────────────────────────────────────────
log.info("=" * 50)
log.info("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
log.info(f"OUTPUT DIR: {OUTPUT_DIR}")
log.info("=" * 50)