"""
train_model.py
Trains Linear Regression, Decision Tree, and Random Forest models.
Saves best model + comparison chart.
"""

import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing  import StandardScaler
from sklearn.linear_model   import LinearRegression
from sklearn.tree           import DecisionTreeRegressor
from sklearn.ensemble       import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics        import mean_absolute_error, mean_squared_error, r2_score

from src.preprocess import load_data, engineer_features, encode_features

IMG_DIR   = "static/images"
MODEL_DIR = "models"

def ensure_dirs():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

def get_feature_matrix(df: pd.DataFrame):
    drop_cols = ["price_in_1000s", "price_per_sqft"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].astype(float)
    y = df["price_in_1000s"].astype(float)
    return X, y, feature_cols

def train_and_evaluate():
    ensure_dirs()

    # ── Data prep ───────────────────────────────────────────────────────────
    df = load_data()
    df = engineer_features(df)
    df = encode_features(df)

    X, y, feature_cols = get_feature_matrix(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Models ──────────────────────────────────────────────────────────────
    models = {
        "Linear Regression":    LinearRegression(),
        "Decision Tree":        DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest":        RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42),
        "Gradient Boosting":    GradientBoostingRegressor(n_estimators=150, max_depth=4, random_state=42),
    }

    results = {}
    trained = {}

    for name, model in models.items():
        Xtr = X_train_s if name == "Linear Regression" else X_train
        Xte = X_test_s  if name == "Linear Regression" else X_test

        model.fit(Xtr, y_train)
        preds = model.predict(Xte)

        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)

        results[name] = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}
        trained[name] = (model, preds)
        print(f"{name:25s}  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")

    # ── Best model = highest R² ──────────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = trained[best_name][0]
    best_preds  = trained[best_name][1]
    print(f"\n🏆 Best model: {best_name}")

    # ── Save model & scaler & metadata ──────────────────────────────────────
    with open(f"{MODEL_DIR}/best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{MODEL_DIR}/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)
    with open(f"{MODEL_DIR}/model_results.json", "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)
    with open(f"{MODEL_DIR}/best_model_name.txt", "w") as f:
        f.write(best_name)

    # ── Chart 1: Actual vs Predicted ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, best_preds, alpha=0.45, color="#264653", s=25, edgecolors="none")
    lims = [min(y_test.min(), best_preds.min()) - 20,
            max(y_test.max(), best_preds.max()) + 20]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_title(f"Actual vs Predicted — {best_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual Price ($1000s)")
    ax.set_ylabel("Predicted Price ($1000s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/actual_vs_predicted.png", dpi=120)
    plt.close(fig)

    # ── Chart 2: Model comparison bars ──────────────────────────────────────
    names  = list(results.keys())
    r2s    = [results[n]["R2"] for n in names]
    maes   = [results[n]["MAE"] for n in names]
    colors = ["#2a9d8f" if n == best_name else "#8ecae6" for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh(names, r2s, color=colors)
    axes[0].set_title("R² Score (higher = better)", fontweight="bold")
    axes[0].set_xlim(0, 1)
    for i, v in enumerate(r2s):
        axes[0].text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=9)

    axes[1].barh(names, maes, color=colors)
    axes[1].set_title("MAE ($1000s) — lower = better", fontweight="bold")
    for i, v in enumerate(maes):
        axes[1].text(v + 0.5, i, f"${v:.1f}K", va="center", fontsize=9)

    fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/model_comparison.png", dpi=120)
    plt.close(fig)

    # ── Chart 3: Feature Importances (RF / GB) ─────────────────────────────
    if hasattr(best_model, "feature_importances_"):
        fi = pd.Series(best_model.feature_importances_, index=feature_cols)
        fi_top = fi.nlargest(15)
        fig, ax = plt.subplots(figsize=(8, 5))
        fi_top.sort_values().plot(kind="barh", color="#e9c46a", ax=ax)
        ax.set_title(f"Top 15 Feature Importances — {best_name}", fontweight="bold")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(f"{IMG_DIR}/feature_importances.png", dpi=120)
        plt.close(fig)

    # ── Chart 4: Residuals ──────────────────────────────────────────────────
    residuals = np.array(y_test) - best_preds
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(best_preds, residuals, alpha=0.4, color="#f4a261", s=20, edgecolors="none")
    ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
    ax.set_title("Residuals Plot", fontweight="bold")
    ax.set_xlabel("Predicted Price ($1000s)")
    ax.set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/residuals.png", dpi=120)
    plt.close(fig)

    print("\n✅ All charts saved. Models saved to /models/")
    return results, best_name


if __name__ == "__main__":
    train_and_evaluate()
