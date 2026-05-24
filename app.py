
"""
app.py
------
Flask web application — routes, form parsing, template rendering.
Run:  python app.py
"""

import os
import json
from flask import Flask, render_template, request, jsonify, redirect, url_for

import predict as pred

app = Flask(__name__)
app.secret_key = "healthcare_ai_2024"

# ── Feature metadata used to render HTML forms ────────────────────────────────
FORM_CONFIG = {
    "Diabetes": [
        {"name": "Pregnancies",              "label": "Pregnancies",                  "type": "number", "min": 0,    "max": 20,   "step": 1,    "default": 3,    "unit": "times"},
        {"name": "Glucose",                  "label": "Glucose Level",                "type": "number", "min": 44,   "max": 200,  "step": 1,    "default": 120,  "unit": "mg/dL"},
        {"name": "BloodPressure",            "label": "Blood Pressure (Diastolic)",   "type": "number", "min": 24,   "max": 122,  "step": 1,    "default": 72,   "unit": "mmHg"},
        {"name": "SkinThickness",            "label": "Skin Thickness",               "type": "number", "min": 7,    "max": 99,   "step": 1,    "default": 23,   "unit": "mm"},
        {"name": "Insulin",                  "label": "Insulin Level",                "type": "number", "min": 14,   "max": 846,  "step": 1,    "default": 85,   "unit": "μU/mL"},
        {"name": "BMI",                      "label": "BMI",                          "type": "number", "min": 18,   "max": 67,   "step": 0.1,  "default": 28.5, "unit": "kg/m²"},
        {"name": "DiabetesPedigreeFunction", "label": "Diabetes Pedigree Function",   "type": "number", "min": 0.07, "max": 2.42, "step": 0.01, "default": 0.45, "unit": "score"},
        {"name": "Age",                      "label": "Age",                          "type": "number", "min": 21,   "max": 81,   "step": 1,    "default": 35,   "unit": "years"},
    ],
    "Heart Disease": [
        {"name": "age",      "label": "Age",                              "type": "number",  "min": 29,  "max": 77,   "step": 1,   "default": 52,   "unit": "years"},
        {"name": "sex",      "label": "Sex",                              "type": "select",  "options": [("0","Female"), ("1","Male")],                                   "default": "1"},
        {"name": "cp",       "label": "Chest Pain Type",                  "type": "select",  "options": [("0","Typical Angina"), ("1","Atypical Angina"), ("2","Non-anginal"), ("3","Asymptomatic")], "default": "2"},
        {"name": "trestbps", "label": "Resting Blood Pressure",           "type": "number",  "min": 94,  "max": 200,  "step": 1,   "default": 130,  "unit": "mmHg"},
        {"name": "chol",     "label": "Serum Cholesterol",                "type": "number",  "min": 126, "max": 564,  "step": 1,   "default": 240,  "unit": "mg/dL"},
        {"name": "fbs",      "label": "Fasting Blood Sugar > 120 mg/dL", "type": "select",  "options": [("0","No"), ("1","Yes")],                                         "default": "0"},
        {"name": "restecg",  "label": "Resting ECG Results",              "type": "select",  "options": [("0","Normal"), ("1","ST-T Abnormality"), ("2","LVH")],           "default": "0"},
        {"name": "thalach",  "label": "Max Heart Rate Achieved",          "type": "number",  "min": 71,  "max": 202,  "step": 1,   "default": 150,  "unit": "bpm"},
        {"name": "exang",    "label": "Exercise Induced Angina",          "type": "select",  "options": [("0","No"), ("1","Yes")],                                         "default": "0"},
        {"name": "oldpeak",  "label": "ST Depression (Exercise)",         "type": "number",  "min": 0,   "max": 6.2,  "step": 0.1, "default": 1.0,  "unit": "mm"},
        {"name": "slope",    "label": "Slope of Peak ST Segment",         "type": "select",  "options": [("0","Upsloping"), ("1","Flat"), ("2","Downsloping")],            "default": "1"},
        {"name": "ca",       "label": "Major Vessels (Fluoroscopy)",      "type": "select",  "options": [("0","0"), ("1","1"), ("2","2"), ("3","3")],                      "default": "0"},
        {"name": "thal",     "label": "Thalassemia",                      "type": "select",  "options": [("1","Normal"), ("2","Fixed Defect"), ("3","Reversible Defect")], "default": "2"},
    ],
    "Liver Disease": [
        {"name": "Age",                        "label": "Age",                             "type": "number", "min": 4,    "max": 90,  "step": 1,    "default": 40,  "unit": "years"},
        {"name": "Gender",                     "label": "Gender",                          "type": "select", "options": [("0","Female"), ("1","Male")],                   "default": "1"},
        {"name": "Total_Bilirubin",            "label": "Total Bilirubin",                 "type": "number", "min": 0.4,  "max": 75,  "step": 0.1,  "default": 1.0, "unit": "mg/dL"},
        {"name": "Direct_Bilirubin",           "label": "Direct Bilirubin",                "type": "number", "min": 0.1,  "max": 20,  "step": 0.1,  "default": 0.3, "unit": "mg/dL"},
        {"name": "Alkaline_Phosphotase",       "label": "Alkaline Phosphotase",            "type": "number", "min": 63,   "max": 2110,"step": 1,    "default": 200, "unit": "IU/L"},
        {"name": "Alamine_Aminotransferase",   "label": "Alamine Aminotransferase (ALT)",  "type": "number", "min": 7,    "max": 2000,"step": 1,    "default": 35,  "unit": "IU/L"},
        {"name": "Aspartate_Aminotransferase", "label": "Aspartate Aminotransferase (AST)","type": "number", "min": 10,   "max": 4929,"step": 1,    "default": 40,  "unit": "IU/L"},
        {"name": "Total_Protiens",             "label": "Total Proteins",                  "type": "number", "min": 2.7,  "max": 9.6, "step": 0.1,  "default": 6.8, "unit": "g/dL"},
        {"name": "Albumin",                    "label": "Albumin",                         "type": "number", "min": 0.9,  "max": 5.5, "step": 0.1,  "default": 3.5, "unit": "g/dL"},
        {"name": "Albumin_and_Globulin_Ratio", "label": "Albumin / Globulin Ratio",        "type": "number", "min": 0.3,  "max": 2.8, "step": 0.01, "default": 1.0, "unit": "ratio"},
    ],
}

MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost (GBM)"]
DISEASES    = list(FORM_CONFIG.keys())


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Landing / home page."""
    trained = pred.models_trained()
    return render_template("index.html", trained=trained, diseases=DISEASES)


@app.route("/predict/<disease>", methods=["GET"])
def predict_form(disease):
    """Render the patient-data input form for the selected disease."""
    if disease not in FORM_CONFIG:
        return redirect(url_for("index"))
    return render_template("predict.html",
                           disease=disease,
                           form_fields=FORM_CONFIG[disease],
                           model_names=MODEL_NAMES)


@app.route("/predict/<disease>", methods=["POST"])
def predict_submit(disease):
    """Process form submission and return result page."""
    if disease not in FORM_CONFIG:
        return redirect(url_for("index"))

    model_name = request.form.get("model_name", "best")
    feature_values = {
        field["name"]: float(request.form.get(field["name"], field.get("default", 0)))
        for field in FORM_CONFIG[disease]
    }

    try:
        result = pred.predict(disease, feature_values, model_name)
    except FileNotFoundError as e:
        return render_template("error.html", message=str(e))

    return render_template("result.html",
                           disease=disease,
                           result=result,
                           feature_values=feature_values,
                           form_fields=FORM_CONFIG[disease])


@app.route("/dashboard")
def dashboard():
    """Model comparison dashboard with charts and metric tables."""
    results = pred.load_results()
    if not results:
        return render_template("error.html",
                               message="No trained models found. Run python train_models.py first.")
    return render_template("dashboard.html",
                           results=results,
                           diseases=DISEASES,
                           model_names=MODEL_NAMES)


# ── JSON API (optional programmatic access) ──────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    JSON endpoint for programmatic predictions.
    POST body: { "disease": "...", "features": {...}, "model": "..." }
    """
    data = request.get_json(force=True)
    disease  = data.get("disease", "")
    features = data.get("features", {})
    model    = data.get("model", "best")

    if disease not in FORM_CONFIG:
        return jsonify({"error": f"Unknown disease: {disease}"}), 400

    try:
        result = pred.predict(disease, features, model)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/results")
def api_results():
    """Return all model evaluation metrics as JSON."""
    return jsonify(pred.load_results())


@app.route("/train", methods=["POST"])
def train():
    """Trigger training from the web UI (dev convenience)."""
    try:
        from train_models import run_training
        run_training()
        return jsonify({"status": "ok", "message": "Training complete"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not pred.models_trained():
        print("⚠  Models not found — running training first …")
        from train_models import run_training
        run_training()
    app.run(debug=True, host="0.0.0.0", port=5000)
