"""
predict.py
----------
Loads saved model pipelines and exposes a clean predict() API
used by the Flask routes. No training logic here.
"""

import os
import pickle
import json
import numpy as np
import pandas as pd

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ── Feature definitions (must match train_models.py) ─────────────────────────
DISEASE_FEATURES = {
    "Diabetes": ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                 "Insulin","BMI","DiabetesPedigreeFunction","Age"],
    "Heart Disease": ["age","sex","cp","trestbps","chol","fbs","restecg",
                      "thalach","exang","oldpeak","slope","ca","thal"],
    "Liver Disease": ["Age","Gender","Total_Bilirubin","Direct_Bilirubin",
                      "Alkaline_Phosphotase","Alamine_Aminotransferase",
                      "Aspartate_Aminotransferase","Total_Protiens",
                      "Albumin","Albumin_and_Globulin_Ratio"],
}

# ── Model key mapping ─────────────────────────────────────────────────────────
MODEL_KEYS = {
    "Logistic Regression": "logistic_regression",
    "Random Forest":       "random_forest",
    "XGBoost (GBM)":       "xgboost_(gbm)",
}

# Module-level cache so we don't re-load pkl files on every request
_model_cache: dict = {}


def _get_model(disease: str, model_name: str):
    """Load (or return cached) sklearn pipeline for disease + model combo."""
    cache_key = f"{disease}|{model_name}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    slug     = disease.lower().replace(" ", "_")
    mk       = MODEL_KEYS.get(model_name, model_name.lower().replace(" ","_"))
    filename = f"{slug}_{mk}.pkl"
    path     = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {filename}\n"
            "Please run  python train_models.py  first."
        )

    with open(path, "rb") as f:
        pipeline = pickle.load(f)

    _model_cache[cache_key] = pipeline
    return pipeline


def get_features(disease: str) -> list:
    """Return ordered feature list for the given disease."""
    return DISEASE_FEATURES[disease]


def predict(disease: str, feature_values: dict, model_name: str = "best") -> dict:
    """
    Run inference for one patient record.

    Parameters
    ----------
    disease       : "Diabetes" | "Heart Disease" | "Liver Disease"
    feature_values: {feature_name: numeric_value, ...}
    model_name    : model display name, or "best" to use the top model

    Returns
    -------
    {
      "prediction":   0 or 1,
      "label":        "Positive" | "Negative",
      "probability":  float (0–1),
      "model_used":   str,
      "confidence":   "High" | "Medium" | "Low"
    }
    """
    if model_name == "best":
        meta_path = os.path.join(MODEL_DIR, "best_models.json")
        with open(meta_path) as f:
            meta = json.load(f)
        model_name = meta[disease]["model_name"]

    pipeline = _get_model(disease, model_name)
    features = get_features(disease)

    # Build a single-row DataFrame to preserve feature names (avoids sklearn warnings)
    row = {feat: [float(feature_values.get(feat, 0))] for feat in features}
    X   = pd.DataFrame(row)

    prediction  = int(pipeline.predict(X)[0])
    probability = float(pipeline.predict_proba(X)[0][1])

    # Confidence tier
    if probability > 0.75 or probability < 0.25:
        confidence = "High"
    elif probability > 0.60 or probability < 0.40:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "prediction":  prediction,
        "label":       "Positive" if prediction == 1 else "Negative",
        "probability": round(probability * 100, 1),
        "model_used":  model_name,
        "confidence":  confidence
    }


def load_results() -> dict:
    """Load the pre-computed evaluation metrics from disk."""
    path = os.path.join(MODEL_DIR, "results.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def models_trained() -> bool:
    """Quick check: are trained models available?"""
    return os.path.exists(os.path.join(MODEL_DIR, "results.json"))
