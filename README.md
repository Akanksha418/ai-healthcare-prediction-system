# 🏥 MedAI — Healthcare Disease Prediction Platform

AI/ML web application for predicting Diabetes, Heart Disease, and Liver Disease
using Logistic Regression, Random Forest, and Gradient Boosting (XGBoost-equivalent).

---

## 📁 Project Structure

```
healthcare_ai/
├── app.py                  # Flask web application (routes, API)
├── train_models.py         # Dataset generation, model training, chart creation
├── predict.py              # Inference API (load models, run predictions)
├── requirements.txt        # Python dependencies
│
├── models/                 # Saved .pkl pipelines + results.json
│   ├── diabetes_logistic_regression.pkl
│   ├── diabetes_random_forest.pkl
│   ├── diabetes_xgboost_(gbm).pkl
│   ├── heart_disease_*.pkl
│   ├── liver_disease_*.pkl
│   ├── results.json        # Evaluation metrics
│   └── best_models.json    # Best model per disease
│
├── data/                   # Generated CSV datasets
│   ├── diabetes.csv
│   ├── heart_disease.csv
│   └── liver_disease.csv
│
├── static/
│   └── images/             # All charts (ROC, bar, radar, CM)
│
└── templates/              # Jinja2 HTML templates
    ├── base.html           # Shared layout + design system
    ├── index.html          # Landing page
    ├── predict.html        # Patient input form
    ├── result.html         # Prediction result page
    ├── dashboard.html      # Model comparison dashboard
    └── error.html          # Error page
```

---

## ⚙️ Setup & Run

### 1. Install dependencies

```bash
pip install flask pandas numpy scikit-learn matplotlib seaborn
# Optional but recommended:
pip install xgboost
```

### 2. Train the models (one-time)

```bash
cd healthcare_ai
python train_models.py
```

This will:
- Generate synthetic clinical datasets (3 × 1000 rows)
- Train 9 pipelines (3 models × 3 diseases)
- Save `.pkl` files to `models/`
- Generate all charts to `static/images/`
- Print evaluation metrics to the console

### 3. Start the Flask app

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

> The app auto-trains models on first launch if `models/results.json` is missing.

---

## 🔬 ML Models

| Model                | Library                              | Notes                        |
|----------------------|--------------------------------------|------------------------------|
| Logistic Regression  | `sklearn.linear_model`               | Fast, interpretable baseline |
| Random Forest        | `sklearn.ensemble`                   | Robust ensemble method       |
| XGBoost (GBM)        | `sklearn.ensemble.GradientBoosting`  | High-accuracy boosting       |

> If `xgboost` is installed, swap `GradientBoostingClassifier` for `xgboost.XGBClassifier`.

---

## 📊 Evaluation Metrics

Each model is evaluated on a held-out 20% test set using:
- **Accuracy** — fraction of correct predictions
- **Precision** — of all positive predictions, how many are correct
- **Recall** — of all actual positives, how many did we catch
- **ROC-AUC** — area under the ROC curve (0.5 = random, 1.0 = perfect)
- **CV-AUC** — 5-fold cross-validated AUC (robustness check)

---

## 🌐 Routes

| Route                    | Method      | Description                     |
|--------------------------|-------------|---------------------------------|
| `/`                      | GET         | Landing page                    |
| `/predict/<disease>`     | GET         | Patient input form              |
| `/predict/<disease>`     | POST        | Submit and get prediction       |
| `/dashboard`             | GET         | Model comparison dashboard      |
| `/api/predict`           | POST (JSON) | Programmatic prediction API     |
| `/api/results`           | GET (JSON)  | All evaluation metrics as JSON  |
| `/train`                 | POST        | Re-trigger training (dev use)   |

### API Example

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "disease": "Diabetes",
    "model": "Random Forest",
    "features": {
      "Pregnancies": 3,
      "Glucose": 148,
      "BloodPressure": 72,
      "SkinThickness": 35,
      "Insulin": 0,
      "BMI": 33.6,
      "DiabetesPedigreeFunction": 0.627,
      "Age": 50
    }
  }'
```

---

## ⚠️ Disclaimer

This application is intended for **educational and research purposes only**.
It does **not** constitute medical advice, diagnosis, or treatment.
Always consult a qualified healthcare professional for clinical decisions.
