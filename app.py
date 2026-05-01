"""
app.py  –  Flask web server for the House Price Prediction Dashboard
"""

import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__, template_folder="templates", static_folder="static")

# ── Lazy-load model results ──────────────────────────────────────────────────
def get_model_results():
    path = "models/model_results.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"results": {}, "best_model": "Not trained yet"}

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    results = get_model_results()
    return render_template("index.html", results=results)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        from src.predict import predict_price
        result = predict_price(data)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/model_results")
def model_results():
    return jsonify(get_model_results())

@app.route("/api/dataset_stats")
def dataset_stats():
    try:
        import pandas as pd
        df = pd.read_csv("data/housing_data.csv")
        stats = {
            "total_rows": len(df),
            "avg_price":  round(df["price_in_1000s"].mean(), 1),
            "max_price":  round(df["price_in_1000s"].max(), 1),
            "min_price":  round(df["price_in_1000s"].min(), 1),
            "locations":  sorted(df["location"].unique().tolist()),
            "furnishing": sorted(df["furnishing"].unique().tolist()),
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/chart_list")
def chart_list():
    img_dir = "static/images"
    charts = []
    if os.path.exists(img_dir):
        charts = [f for f in os.listdir(img_dir) if f.endswith(".png")]
    return jsonify(sorted(charts))

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
