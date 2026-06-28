# CX Churn Intelligence Platform
### AI Resolution Bias & Silent Churn Prediction Dashboard

A Streamlit analytics platform investigating why customers marked as **"Successfully Resolved"** by AI support systems churn 30–60 days later.

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/cx-churn-intelligence.git
cd cx-churn-intelligence
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
pip install -r requirements.txt
streamlit run app.py
```

App opens at `http://localhost:8501`

---

## ☁️ Deploy to Streamlit Cloud (one-click)

1. Push this repo to GitHub (keep all files exactly as structured)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account → select repo
4. **Main file path:** `app.py`
5. Click **Deploy** — no extra config needed

> **Note:** `utils/__init__.py` and `pages/__init__.py` are required for Streamlit Cloud's module resolution. They are included in this repo.

---

## 📊 Platform Pages

| Page | Description |
|------|-------------|
| **🏠 Overview** | KPI dashboard, churn summary, silent churner spotlight |
| **1 · Descriptive Analysis** | Cross-tabs, value counts, distributions, score comparisons |
| **2 · Bias Detection** | Chi-square tests, group-wise churn rates, intersectional heatmaps |
| **3 · ML Classification** | Feature engineering, SMOTE, KNN / DT / RF / GB training |
| **4 · Model Evaluation** | ROC-AUC, confusion matrices, Precision/Recall/F1 |
| **5 · Findings** | Bias summary, model recommendations, high-risk watchlist |

---

## 🗂️ Project Structure

```
cx_churn_intelligence/
├── app.py                              ← Overview page (entry point)
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml                    ← Navy/orange theme
├── assets/
│   └── cx_survey_500_responses.xlsx   ← Dataset
├── pages/
│   ├── __init__.py                    ← Required for Cloud imports
│   ├── 1_Descriptive_Analysis.py
│   ├── 2_Bias_Detection.py
│   ├── 3_ML_Classification.py
│   ├── 4_Model_Evaluation.py
│   └── 5_Findings.py
└── utils/
    ├── __init__.py                    ← Required for Cloud imports
    ├── data_loader.py
    └── plot_style.py
```

---

## 🤖 Models

| Model | Notes |
|-------|-------|
| KNN | Baseline |
| Decision Tree | Explainable rules |
| Random Forest | Stable & interpretable |
| **Gradient Boosting** | ⭐ Best for Silent Churn detection |

SMOTE applied by default to handle class imbalance.

---

## 🔑 Key Findings

1. Silent Churners = ~35–40% of all churned customers (resolved but left)  
2. Customers 55+ and income <$30k face significantly higher churn (p < 0.01)  
3. Team Delta shows worst outcomes across all issue types  
4. Customer Effort Score is the #1 behavioral churn predictor  
5. Gradient Boosting achieves highest ROC-AUC for minority-class (churn) detection  

---

## 📋 Requirements

Python 3.9+ | See `requirements.txt`
