# 🏠 House Price Prediction using Regression Models

> A complete, industry-oriented Machine Learning project with interactive browser dashboard — perfect for your Data Science / ML portfolio on GitHub.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2+-orange?style=flat-square&logo=scikit-learn)
![Flask](https://img.shields.io/badge/Flask-2.3+-black?style=flat-square&logo=flask)
![Status](https://img.shields.io/badge/Status-Active-green?style=flat-square)

---

## 📌 Problem Statement

Real estate pricing is complex and subjective. Buyers overpay; sellers under-price; banks struggle with fair valuations. This project builds a **machine learning regression system** that predicts house prices from property features — automating what typically requires expensive appraisers.

---

## 🌍 Industry Relevance

| Stakeholder | Use Case |
|---|---|
| 🏦 Banks & Lenders | Automated mortgage valuation |
| 🏢 Property Portals | "Zestimate"-style price estimates |
| 💼 Investors | Identify underpriced properties |
| 🏠 Buyers & Sellers | Data-driven negotiation |
| 🏛️ Government | Property tax assessment |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Pandas & NumPy** — data manipulation
- **Matplotlib & Seaborn** — visualisations
- **Scikit-learn** — ML models
- **Flask** — web dashboard

---

## 📊 Dataset

Synthetic dataset of **1,000 house records** with features:

| Feature | Description |
|---|---|
| `location` | Neighbourhood (Downtown, Suburbs, Uptown, etc.) |
| `bedrooms` | Number of bedrooms (1–5) |
| `bathrooms` | Number of bathrooms (1–4) |
| `area_sqft` | Total floor area |
| `age_years` | Property age in years |
| `parking` | Parking spaces (0, 1, 2) |
| `furnishing` | Furnished / Semi / Unfurnished |
| `floors` | Number of floors |
| `school_dist_km` | Distance to nearest school |
| `hospital_dist_km` | Distance to nearest hospital |
| `has_garden` | Garden available (0/1) |
| `has_pool` | Swimming pool available (0/1) |
| `price_in_1000s` | **Target variable** |

---

## 🤖 Models Trained

| Model | Notes |
|---|---|
| Linear Regression | Baseline; fast, interpretable |
| Decision Tree | Handles non-linearity, prone to overfitting |
| Random Forest | Ensemble; robust, top performer |
| Gradient Boosting | Sequential ensemble; excellent accuracy |

---

## 📈 Results (sample)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | ~22 | ~28 | ~0.75 |
| Decision Tree | ~18 | ~24 | ~0.82 |
| Random Forest | ~12 | ~16 | ~0.92 |
| Gradient Boosting | ~11 | ~15 | ~0.93 |

*Best model auto-selected and saved.*

---

## 🚀 How to Run

### Prerequisites
- Python 3.10 or later
- pip

### Quick Start (3 commands)

```bash
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/House-Price-Prediction.git
cd House-Price-Prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run everything (generates data + trains models + opens dashboard)
python main.py
```

Then open your browser at: **http://localhost:5000**

---

## 📁 Folder Structure

```
House-Price-Prediction/
│
├── data/                    # Auto-generated CSV dataset
├── models/                  # Saved trained models (.pkl)
├── src/
│   ├── generate_data.py     # Synthetic dataset creator
│   ├── preprocess.py        # EDA + feature engineering
│   ├── train_model.py       # Model training & evaluation
│   └── predict.py           # Inference for new inputs
├── static/
│   └── images/              # Generated charts (PNG)
├── templates/
│   └── index.html           # Full browser dashboard
├── outputs/                 # Extra outputs
├── app.py                   # Flask web server
├── main.py                  # One-shot setup runner
├── requirements.txt
└── README.md
```

---

## 🌐 Dashboard Features

- **📊 Overview** — dataset stats + 4 key charts
- **🔮 Predict Price** — interactive form with live prediction
- **📈 EDA Charts** — 6 exploratory analysis charts (click to enlarge)
- **🤖 Models** — comparison table + evaluation charts
- **📚 About** — ML workflow, industry context, interview prep

---

## 📸 Screenshots

| Dashboard Overview | Price Predictor |
|---|---|
| ![overview](static/images/model_comparison.png) | ![predict](static/images/actual_vs_predicted.png) |

---

## 🎓 Learning Outcomes

- End-to-end ML pipeline from raw data to deployed model
- Feature engineering (encoding, scaling, derived features)
- Multi-model comparison with proper evaluation metrics
- REST API design with Flask
- Interactive dashboard development

---

## 🏷️ GitHub Tags

`machine-learning` `house-price-prediction` `regression` `random-forest`
`scikit-learn` `flask` `python` `data-science` `portfolio` `student-project`

---

## 👤 Author

Built as a portfolio project for Data Science / ML roles.

---

## 📄 License

MIT License — free to use, modify, and share.
