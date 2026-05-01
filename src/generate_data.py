"""
generate_data.py
Generates a synthetic housing dataset that mimics real-world patterns.
"""

import numpy as np
import pandas as pd
import os

def generate_housing_data(n_samples=1000, random_state=42):
    np.random.seed(random_state)

    locations = {
        "Downtown":    {"base": 120, "noise": 20},
        "Suburbs":     {"base": 75,  "noise": 15},
        "Uptown":      {"base": 100, "noise": 18},
        "Old Town":    {"base": 60,  "noise": 12},
        "Tech District":{"base": 110, "noise": 22},
        "Riverside":   {"base": 90,  "noise": 17},
    }
    loc_names = list(locations.keys())

    location      = np.random.choice(loc_names, n_samples)
    bedrooms      = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.05, 0.20, 0.40, 0.25, 0.10])
    bathrooms     = np.clip(bedrooms - np.random.choice([0, 1], n_samples, p=[0.6, 0.4]), 1, 5)
    area_sqft     = (bedrooms * 300 + np.random.normal(0, 150, n_samples)).clip(400, 5000).astype(int)
    age_years     = np.random.randint(0, 50, n_samples)
    parking       = np.random.choice([0, 1, 2], n_samples, p=[0.15, 0.55, 0.30])
    furnishing    = np.random.choice(["Furnished", "Semi-Furnished", "Unfurnished"], n_samples,
                                     p=[0.30, 0.45, 0.25])
    floors        = np.random.randint(1, 6, n_samples)
    school_dist   = np.round(np.random.uniform(0.2, 5.0, n_samples), 1)  # km
    hospital_dist = np.round(np.random.uniform(0.5, 10.0, n_samples), 1)
    has_garden    = np.random.choice([0, 1], n_samples, p=[0.60, 0.40])
    has_pool      = np.random.choice([0, 1], n_samples, p=[0.80, 0.20])

    # --- Price calculation (in $1000s) ---
    price = np.zeros(n_samples)
    for i, loc in enumerate(location):
        base = locations[loc]["base"]
        noise = locations[loc]["noise"]
        price[i] = (
            base * (area_sqft[i] / 1000)
            + bedrooms[i] * 8
            + bathrooms[i] * 6
            - age_years[i] * 0.8
            + parking[i] * 5
            + (15 if furnishing[i] == "Furnished" else 7 if furnishing[i] == "Semi-Furnished" else 0)
            + has_garden[i] * 12
            + has_pool[i] * 20
            - school_dist[i] * 3
            + np.random.normal(0, noise)
        )
    price = price.clip(50, 1500).round(1)

    df = pd.DataFrame({
        "location":       location,
        "bedrooms":       bedrooms,
        "bathrooms":      bathrooms,
        "area_sqft":      area_sqft,
        "age_years":      age_years,
        "parking":        parking,
        "furnishing":     furnishing,
        "floors":         floors,
        "school_dist_km": school_dist,
        "hospital_dist_km": hospital_dist,
        "has_garden":     has_garden,
        "has_pool":       has_pool,
        "price_in_1000s": price,
    })
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_housing_data(1000)
    df.to_csv("data/housing_data.csv", index=False)
    print(f"Dataset created: {df.shape[0]} rows × {df.shape[1]} columns")
    print(df.head())
