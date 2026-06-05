import shap
import lime
import lime.lime_tabular

import pandas as pd
import numpy as np

from tensorflow.keras.models import load_model

from preprocess import preprocess_data

# LOAD TRAINED MODEL
model = load_model("models/stock_model.h5")

# LOAD DATA
X_train, X_test, y_train, y_test = preprocess_data()

# -----------------------------
# SHAP EXPLAINABILITY
# -----------------------------

print("\nGenerating SHAP Explainer...")

explainer = shap.Explainer(
    model,
    X_train
)

shap_values = explainer(X_test)

print("\nSHAP Explainability Ready")

# -----------------------------
# LIME EXPLAINABILITY
# -----------------------------

print("\nGenerating LIME Explainer...")

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train,
    mode="classification"
)

exp = lime_explainer.explain_instance(
    X_test[0],
    model.predict
)

print("\nLIME Explainability Ready")