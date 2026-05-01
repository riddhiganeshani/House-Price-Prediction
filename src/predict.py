"""
predict.py
Loads trained model and predicts price for new house inputs.
"""

import json, pickle
import numpy as np
import pandas as pd
from src.preprocess import engineer_features, encode_features

MODEL_DIR = "models"

def load_artifacts():
    with open(f"{MODEL_DIR}/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"{MODEL_DIR}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{MODEL_DIR}/feature_cols.json") as f:
        feature_cols = json.load(f)
    with open(f"{MODEL_DIR}/best_model_name.txt") as f:
        model_name = f.read().strip()
    return model, scaler, feature_cols, model_name

def predict_price(inputs: dict) -> dict:
    """
    inputs example:
    {
        "location": "Downtown",
        "bedrooms": 3,
        "bathrooms": 2,
        "area_sqft": 1500,
        "age_years": 5,
        "parking": 1,
        "furnishing": "Semi-Furnished",
        "floors": 2,
        "school_dist_km": 1.2,
        "hospital_dist_km": 2.5,
        "has_garden": 1,
        "has_pool": 0
    }
    """
    model, scaler, feature_cols, model_name = load_artifacts()

    df = pd.DataFrame([inputs])
    df = engineer_features(df)
    df = encode_features(df)

    # Align columns
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_cols]

    # Use scaler only for Linear Regression
    if model_name == "Linear Regression":
        X = scaler.transform(df.astype(float))
    else:
        X = df.astype(float).values

    pred = model.predict(X)[0]
    pred_dollars = round(pred * 1000, 0)

    return {
        "predicted_price_1000s": round(pred, 2),
        "predicted_price_usd":   int(pred_dollars),
        "model_used": model_name,
        "confidence_range": {
            "low":  int(pred_dollars * 0.90),
            "high": int(pred_dollars * 1.10),
        }
    }


if __name__ == "__main__":
    sample = {
        "location": "Downtown",
        "bedrooms": 3,
        "bathrooms": 2,
        "area_sqft": 1600,
        "age_years": 8,
        "parking": 1,
        "furnishing": "Furnished",
        "floors": 3,
        "school_dist_km": 1.0,
        "hospital_dist_km": 2.0,
        "has_garden": 1,
        "has_pool": 0,
    }
    result = predict_price(sample)
    print("\n🏠 House Price Prediction")
    print(f"   Predicted Price : ${result['predicted_price_usd']:,}")
    print(f"   Range           : ${result['confidence_range']['low']:,} – ${result['confidence_range']['high']:,}")
    print(f"   Model Used      : {result['model_used']}")
