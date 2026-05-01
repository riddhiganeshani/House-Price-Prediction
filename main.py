"""
main.py  —  One-shot setup: generate data → EDA charts → train models → launch app
Run: python main.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

print("=" * 60)
print("  🏠 HOUSE PRICE PREDICTION — ML DASHBOARD")
print("=" * 60)

# ── Step 1: Generate Dataset ─────────────────────────────────────────────────
print("\n[1/4] 📊 Generating synthetic housing dataset …")
from src.generate_data import generate_housing_data
import os
os.makedirs("data", exist_ok=True)
df = generate_housing_data(1000)
df.to_csv("data/housing_data.csv", index=False)
print(f"      ✅ Dataset saved → data/housing_data.csv  ({len(df)} rows)")

# ── Step 2: EDA Charts ───────────────────────────────────────────────────────
print("\n[2/4] 📈 Generating EDA charts …")
from src.preprocess import engineer_features, save_eda_charts, load_data
df = load_data()
df = engineer_features(df)
save_eda_charts(df)
print("      ✅ EDA charts saved → static/images/")

# ── Step 3: Train Models ─────────────────────────────────────────────────────
print("\n[3/4] 🤖 Training regression models …")
from src.train_model import train_and_evaluate
results, best = train_and_evaluate()
print(f"      ✅ Best model: {best}  |  R² = {results[best]['R2']}")

# ── Step 4: Launch Flask ─────────────────────────────────────────────────────
print("\n[4/4] 🌐 Starting Flask dashboard …")
print("=" * 60)
print("  ✅ Setup complete!")
print("  🌐 Open your browser at:  http://localhost:5000")
print("  🛑 Press Ctrl+C to stop the server")
print("=" * 60)

from app import app
app.run(debug=False, host="0.0.0.0", port=5000)
