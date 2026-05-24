"""
train_models.py
---------------
Generates synthetic datasets for Diabetes, Heart Disease, and Liver Disease,
trains Logistic Regression, Random Forest, and Gradient Boosting (XGBoost-equivalent)
models on each, evaluates them, and saves all artifacts to disk.
"""

import os
import pickle
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              roc_auc_score, confusion_matrix, roc_curve)
from sklearn.pipeline import Pipeline
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static", "images")

for d in [MODEL_DIR, DATA_DIR, STATIC_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC DATASET GENERATORS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_diabetes_dataset(n=1000):
    """
    Pima-Indians-inspired diabetes dataset.
    Features: Pregnancies, Glucose, BloodPressure, SkinThickness,
              Insulin, BMI, DiabetesPedigreeFunction, Age
    """
    pos = int(n * 0.35)
    neg = n - pos

    def sample(mean, std, size, low=0):
        return np.clip(np.random.normal(mean, std, size), low, None)

    # Positive (diabetic)
    d_pos = pd.DataFrame({
        "Pregnancies":               sample(4.5, 3.0, pos, 0),
        "Glucose":                   sample(141, 31, pos, 44),
        "BloodPressure":             sample(73, 12, pos, 24),
        "SkinThickness":             sample(29, 12, pos, 7),
        "Insulin":                   sample(155, 118, pos, 14),
        "BMI":                       sample(35.5, 6.5, pos, 18),
        "DiabetesPedigreeFunction":  sample(0.55, 0.32, pos, 0.078),
        "Age":                       sample(37, 10, pos, 21),
        "Outcome": 1
    })
    # Negative (healthy)
    d_neg = pd.DataFrame({
        "Pregnancies":               sample(2.8, 2.5, neg, 0),
        "Glucose":                   sample(110, 26, neg, 44),
        "BloodPressure":             sample(69, 11, neg, 24),
        "SkinThickness":             sample(22, 10, neg, 7),
        "Insulin":                   sample(85, 75, neg, 14),
        "BMI":                       sample(30.5, 5.5, neg, 18),
        "DiabetesPedigreeFunction":  sample(0.38, 0.22, neg, 0.078),
        "Age":                       sample(30, 9, neg, 21),
        "Outcome": 0
    })
    df = pd.concat([d_pos, d_neg], ignore_index=True).sample(frac=1, random_state=SEED)
    df["Pregnancies"] = df["Pregnancies"].round().astype(int)
    return df


def generate_heart_disease_dataset(n=1000):
    """
    Cleveland-heart-disease-inspired dataset.
    Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach,
              exang, oldpeak, slope, ca, thal
    """
    pos = int(n * 0.46)
    neg = n - pos

    def s(mean, std, size, low=None, high=None):
        arr = np.random.normal(mean, std, size)
        if low  is not None: arr = np.clip(arr, low,  None)
        if high is not None: arr = np.clip(arr, None, high)
        return arr

    def make(size, positive):
        g = 1 if positive else 0
        return pd.DataFrame({
            "age":      s(56 if g else 52, 9, size, 29, 77).round().astype(int),
            "sex":      np.random.randint(0, 2, size),
            "cp":       np.random.choice([0,1,2,3], size,
                                         p=[0.47,0.16,0.28,0.09] if g else [0.20,0.22,0.40,0.18]),
            "trestbps": s(134 if g else 129, 18, size, 94, 200).round().astype(int),
            "chol":     s(251 if g else 243, 51, size, 126, 564).round().astype(int),
            "fbs":      np.random.choice([0,1], size, p=[0.85, 0.15]),
            "restecg":  np.random.choice([0,1,2], size, p=[0.48,0.46,0.06]),
            "thalach":  s(139 if g else 158, 23, size, 71, 202).round().astype(int),
            "exang":    np.random.choice([0,1], size, p=[0.42,0.58] if g else [0.83,0.17]),
            "oldpeak":  np.clip(np.random.exponential(1.6 if g else 0.6, size), 0, 6.2).round(1),
            "slope":    np.random.choice([0,1,2], size, p=[0.46,0.33,0.21] if g else [0.07,0.38,0.55]),
            "ca":       np.random.choice([0,1,2,3], size, p=[0.33,0.28,0.22,0.17] if g else [0.72,0.14,0.09,0.05]),
            "thal":     np.random.choice([1,2,3], size, p=[0.06,0.18,0.76] if g else [0.06,0.54,0.40]),
            "target":   g
        })

    df = pd.concat([make(pos, True), make(neg, False)], ignore_index=True).sample(frac=1, random_state=SEED)
    return df


def generate_liver_disease_dataset(n=1000):
    """
    Indian-liver-patient-inspired dataset.
    Features: Age, Gender, Total_Bilirubin, Direct_Bilirubin,
              Alkaline_Phosphotase, Alamine_Aminotransferase,
              Aspartate_Aminotransferase, Total_Protiens,
              Albumin, Albumin_and_Globulin_Ratio
    """
    pos = int(n * 0.71)
    neg = n - pos

    def s(mean, std, size, low=0):
        return np.clip(np.random.normal(mean, std, size), low, None)

    def make(size, positive):
        g = 1 if positive else 0
        return pd.DataFrame({
            "Age":                          s(45 if g else 36, 14, size, 4).round().astype(int),
            "Gender":                       np.random.choice([0,1], size, p=[0.25,0.75]),
            "Total_Bilirubin":              np.clip(np.random.exponential(3.2 if g else 0.8, size), 0.4, 75),
            "Direct_Bilirubin":             np.clip(np.random.exponential(1.4 if g else 0.2, size), 0.1, 19.7),
            "Alkaline_Phosphotase":         s(290 if g else 180, 180, size, 63).round().astype(int),
            "Alamine_Aminotransferase":     np.clip(np.random.exponential(65 if g else 25, size), 7, 2000).round().astype(int),
            "Aspartate_Aminotransferase":   np.clip(np.random.exponential(80 if g else 30, size), 10, 4929).round().astype(int),
            "Total_Protiens":               s(6.5 if g else 6.9, 1.1, size, 2.7).round(1),
            "Albumin":                      s(3.1 if g else 3.5, 0.7, size, 0.9).round(1),
            "Albumin_and_Globulin_Ratio":   s(0.94 if g else 1.04, 0.28, size, 0.3).round(2),
            "Dataset":                      g
        })

    df = pd.concat([make(pos, True), make(neg, False)], ignore_index=True).sample(frac=1, random_state=SEED)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  MODEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

def build_pipelines():
    """Return dict of {name: sklearn Pipeline} for each model type."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=8,
                                           min_samples_leaf=4, random_state=SEED))
        ]),
        "XGBoost (GBM)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.08,
                                               max_depth=4, random_state=SEED))
        ])
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, X_test, y_test):
    """Return dict of key metrics for a fitted model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "y_pred":    y_pred.tolist(),
        "y_prob":    y_prob.tolist(),
        "y_test":    y_test.tolist()
    }


def train_disease(name, df, target_col, feature_cols):
    """
    Train all three models on one disease dataset.
    Returns (results_dict, best_model_name, best_pipeline).
    """
    print(f"\n{'='*60}")
    print(f"  Training models for: {name}")
    print(f"{'='*60}")

    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipelines = build_pipelines()
    results   = {}

    for model_name, pipe in pipelines.items():
        print(f"  • Fitting {model_name}…", end=" ", flush=True)
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(pipe, X_test, y_test)
        # 5-fold CV AUC for robustness
        cv_scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                    scoring="roc_auc")
        metrics["cv_auc_mean"] = round(cv_scores.mean(), 4)
        metrics["cv_auc_std"]  = round(cv_scores.std(),  4)
        results[model_name] = metrics
        print(f"AUC={metrics['roc_auc']:.4f}  CV-AUC={metrics['cv_auc_mean']:.4f}±{metrics['cv_auc_std']:.4f}")

    # Pick best model by ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe  = pipelines[best_name]
    print(f"  ★ Best model: {best_name}")
    return results, best_name, best_pipe, X_test, y_test, pipelines


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  CHART GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "Logistic Regression": "#4361EE",
    "Random Forest":       "#F72585",
    "XGBoost (GBM)":       "#4CC9F0"
}
DISEASE_COLORS = {
    "Diabetes":      "#FF6B6B",
    "Heart Disease": "#4ECDC4",
    "Liver Disease": "#FFE66D"
}

def plot_comparison_bars(all_results, metric="roc_auc", filename="bar_comparison.png"):
    """Grouped bar chart comparing models across diseases."""
    diseases     = list(all_results.keys())
    model_names  = list(COLORS.keys())
    x            = np.arange(len(diseases))
    width        = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    for i, mname in enumerate(model_names):
        vals = [all_results[d][mname][metric] for d in diseases]
        bars = ax.bar(x + i*width, vals, width, label=mname,
                      color=COLORS[mname], alpha=0.88, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8,
                    color="white", fontweight="bold")

    ax.set_ylim(0.5, 1.05)
    ax.set_xticks(x + width)
    ax.set_xticklabels(diseases, color="white", fontsize=12)
    ax.tick_params(colors="white")
    ax.set_ylabel(metric.upper().replace("_", " "), color="white", fontsize=12)
    ax.set_title(f"Model Comparison — {metric.upper().replace('_',' ')}", color="white", fontsize=14, pad=16)
    ax.legend(facecolor="#0D1117", labelcolor="white", framealpha=0.7)
    ax.spines[:].set_color("#30363D")
    ax.yaxis.grid(True, color="#30363D", linestyle="--", alpha=0.5, zorder=0)
    plt.tight_layout()
    path = os.path.join(STATIC_DIR, filename)
    plt.savefig(path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Chart saved → {path}")


def plot_roc_curves(disease_name, pipelines_dict, X_test, y_test, filename):
    """ROC curves for all three models on one disease."""
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    for mname, pipe in pipelines_dict.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=COLORS[mname], lw=2, label=f"{mname} (AUC={auc:.3f})")

    ax.plot([0,1],[0,1], color="#555", linestyle="--", lw=1)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")
    ax.set_title(f"ROC Curves — {disease_name}", color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0D1117", labelcolor="white", framealpha=0.7, fontsize=9)
    ax.spines[:].set_color("#30363D")
    ax.yaxis.grid(True, color="#30363D", linestyle="--", alpha=0.4)
    plt.tight_layout()
    path = os.path.join(STATIC_DIR, filename)
    plt.savefig(path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ROC chart saved → {path}")


def plot_metrics_radar(all_results, filename="radar_chart.png"):
    """Radar / spider chart of avg metrics per model."""
    metrics  = ["accuracy", "precision", "recall", "roc_auc"]
    labels   = ["Accuracy", "Precision", "Recall", "ROC-AUC"]
    N        = len(metrics)
    angles   = [n / float(N) * 2 * np.pi for n in range(N)]
    angles  += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    for mname, color in COLORS.items():
        vals = [
            np.mean([all_results[d][mname][m] for d in all_results])
            for m in metrics
        ]
        vals += vals[:1]
        ax.plot(angles, vals, color=color, lw=2, label=mname)
        ax.fill(angles, vals, color=color, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color="white", size=11)
    ax.set_ylim(0.5, 1.0)
    ax.tick_params(colors="white")
    ax.spines["polar"].set_color("#30363D")
    ax.yaxis.set_tick_params(labelcolor="white")
    ax.set_title("Average Model Performance (All Diseases)", color="white", size=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              facecolor="#0D1117", labelcolor="white", framealpha=0.7)
    plt.tight_layout()
    path = os.path.join(STATIC_DIR, filename)
    plt.savefig(path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Radar chart saved → {path}")


def plot_confusion_matrix(disease_name, best_model_name, y_test, y_pred, filename):
    """Heatmap confusion matrix for the best model."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlGn",
                linewidths=1, linecolor="#30363D",
                xticklabels=["Negative","Positive"],
                yticklabels=["Negative","Positive"], ax=ax,
                annot_kws={"size": 14, "color": "black"})
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    ax.set_title(f"Confusion Matrix\n{disease_name} · {best_model_name}", color="white", fontsize=11)
    ax.tick_params(colors="white")
    plt.tight_layout()
    path = os.path.join(STATIC_DIR, filename)
    plt.savefig(path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  CM chart saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

DISEASE_CONFIG = {
    "Diabetes": {
        "generator":   generate_diabetes_dataset,
        "target":      "Outcome",
        "features":    ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                        "Insulin","BMI","DiabetesPedigreeFunction","Age"],
    },
    "Heart Disease": {
        "generator":   generate_heart_disease_dataset,
        "target":      "target",
        "features":    ["age","sex","cp","trestbps","chol","fbs","restecg",
                        "thalach","exang","oldpeak","slope","ca","thal"],
    },
    "Liver Disease": {
        "generator":   generate_liver_disease_dataset,
        "target":      "Dataset",
        "features":    ["Age","Gender","Total_Bilirubin","Direct_Bilirubin",
                        "Alkaline_Phosphotase","Alamine_Aminotransferase",
                        "Aspartate_Aminotransferase","Total_Protiens",
                        "Albumin","Albumin_and_Globulin_Ratio"],
    }
}


def run_training():
    all_results      = {}
    best_models_meta = {}   # { disease: { "model_name": ..., "features": [...] } }

    for disease, cfg in DISEASE_CONFIG.items():
        # 1. Generate / save data
        df = cfg["generator"](1000)
        csv_path = os.path.join(DATA_DIR, f"{disease.lower().replace(' ','_')}.csv")
        df.to_csv(csv_path, index=False)

        # 2. Train
        results, best_name, best_pipe, X_test, y_test, pipelines_dict = train_disease(
            disease, df, cfg["target"], cfg["features"])
        all_results[disease] = results

        # 3. Save every model pipeline
        for mname, pipe in pipelines_dict.items():
            key  = f"{disease.lower().replace(' ','_')}_{mname.lower().replace(' ','_').replace('(','').replace(')','')}"
            path = os.path.join(MODEL_DIR, f"{key}.pkl")
            with open(path, "wb") as f:
                pickle.dump(pipe, f)

        # 4. Record best model metadata
        best_models_meta[disease] = {
            "model_name": best_name,
            "features":   cfg["features"],
            "target":     cfg["target"]
        }

        # 5. Plots for this disease
        slug = disease.lower().replace(" ", "_")
        plot_roc_curves(disease, pipelines_dict, X_test, y_test, f"roc_{slug}.png")
        best_y_pred = results[best_name]["y_pred"]
        plot_confusion_matrix(disease, best_name, y_test.tolist(), best_y_pred,
                              f"cm_{slug}.png")

    # 6. Cross-disease comparison charts
    print("\n── Generating comparison charts ──")
    for metric in ["accuracy", "precision", "recall", "roc_auc"]:
        plot_comparison_bars(all_results, metric, f"bar_{metric}.png")
    plot_metrics_radar(all_results)

    # 7. Persist aggregated results & metadata
    # Strip non-serialisable lists before saving (keep metrics only)
    clean_results = {}
    for disease, models in all_results.items():
        clean_results[disease] = {}
        for mname, m in models.items():
            clean_results[disease][mname] = {
                k: v for k, v in m.items()
                if k not in ("y_pred", "y_prob", "y_test")
            }

    with open(os.path.join(MODEL_DIR, "results.json"), "w") as f:
        json.dump(clean_results, f, indent=2)
    with open(os.path.join(MODEL_DIR, "best_models.json"), "w") as f:
        json.dump(best_models_meta, f, indent=2)

    print("\n✅  Training complete — all models and charts saved.")
    return clean_results, best_models_meta


if __name__ == "__main__":
    run_training()
