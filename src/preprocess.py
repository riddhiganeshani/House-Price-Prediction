"""
preprocess.py
Handles data cleaning, feature engineering, and EDA chart generation.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

IMG_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "images")

def ensure_dirs():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

def load_data(path="data/housing_data.csv"):
    df = pd.read_csv(path)
    return df

# ── Feature Engineering ─────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_per_sqft"] = (df["price_in_1000s"] * 1000 / df["area_sqft"]).round(2)
    df["room_total"]     = df["bedrooms"] + df["bathrooms"]
    df["is_new"]         = (df["age_years"] <= 5).astype(int)
    return df

# ── Encoding ─────────────────────────────────────────────────────────────────
def encode_features(df: pd.DataFrame):
    df = df.copy()
    df = pd.get_dummies(df, columns=["location", "furnishing"], drop_first=False)
    return df

# ── EDA Charts ───────────────────────────────────────────────────────────────
PALETTE = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#8ecae6"]

def save_eda_charts(df: pd.DataFrame):
    ensure_dirs()

    # 1. Price distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df["price_in_1000s"], bins=40, color="#2a9d8f", kde=True, ax=ax)
    ax.set_title("House Price Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Price (in $1000s)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/price_distribution.png", dpi=120)
    plt.close(fig)

    # 2. Correlation heatmap
    num_cols = ["bedrooms", "bathrooms", "area_sqft", "age_years",
                "parking", "school_dist_km", "price_in_1000s"]
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/correlation_heatmap.png", dpi=120)
    plt.close(fig)

    # 3. Price by location
    fig, ax = plt.subplots(figsize=(9, 4))
    loc_avg = df.groupby("location")["price_in_1000s"].median().sort_values(ascending=False)
    bars = ax.bar(loc_avg.index, loc_avg.values, color=PALETTE[:len(loc_avg)])
    ax.set_title("Median Price by Location", fontsize=14, fontweight="bold")
    ax.set_ylabel("Median Price ($1000s)")
    ax.set_xlabel("Location")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"${bar.get_height():.0f}K", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/price_by_location.png", dpi=120)
    plt.close(fig)

    # 4. Price vs Area scatter
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(df["area_sqft"], df["price_in_1000s"],
               alpha=0.4, color="#264653", s=20, edgecolors="none")
    m, b = np.polyfit(df["area_sqft"], df["price_in_1000s"], 1)
    x_line = np.linspace(df["area_sqft"].min(), df["area_sqft"].max(), 200)
    ax.plot(x_line, m * x_line + b, color="#e76f51", linewidth=2, label="Trend")
    ax.set_title("Price vs Area (sqft)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Area (sqft)")
    ax.set_ylabel("Price ($1000s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/price_vs_area.png", dpi=120)
    plt.close(fig)

    # 5. Price by bedrooms
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x="bedrooms", y="price_in_1000s",
                palette=PALETTE, ax=ax)
    ax.set_title("Price Distribution by Bedrooms", fontsize=14, fontweight="bold")
    ax.set_xlabel("Bedrooms")
    ax.set_ylabel("Price ($1000s)")
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/price_by_bedrooms.png", dpi=120)
    plt.close(fig)

    # 6. Furnishing effect
    fig, ax = plt.subplots(figsize=(6, 4))
    furn_avg = df.groupby("furnishing")["price_in_1000s"].mean().sort_values(ascending=False)
    ax.bar(furn_avg.index, furn_avg.values, color=PALETTE[:3])
    ax.set_title("Avg Price by Furnishing Type", fontsize=14, fontweight="bold")
    ax.set_ylabel("Avg Price ($1000s)")
    fig.tight_layout()
    fig.savefig(f"{IMG_DIR}/price_by_furnishing.png", dpi=120)
    plt.close(fig)

    print("✅ EDA charts saved to static/images/")


if __name__ == "__main__":
    df = load_data()
    df = engineer_features(df)
    save_eda_charts(df)
    print(df.head())
