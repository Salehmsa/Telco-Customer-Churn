# 📊 Telco Customer Churn Prediction

End-to-end Machine Learning project that predicts which telecom customers are likely to leave (churn), enabling proactive retention strategies.

**[Live Demo](https://telco-customer-churn-zzefhf4qj3evygs8xjcnhs.streamlit.app/)** | **[Dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)**

---

## Business Problem

Telecom companies lose millions due to customer churn. This project builds a predictive model to:

- Identify at-risk customers before they leave
- Understand the key drivers behind churn
- Provide actionable insights for retention teams
- Deploy a real-time prediction tool for business users

## Project Pipeline

```
Data Loading → EDA → Hypothesis Testing → Data Cleaning → Feature Engineering
→ Model Training → Model Evaluation → Explainability (SHAP) → Deployment (Streamlit)
```

## Key Findings

| Hypothesis | Test | Result |
|---|---|---|
| Month-to-month contracts → higher churn | Chi-Square | Confirmed (p ≈ 0) |
| Higher monthly charges → higher churn | T-Test | Confirmed (p ≈ 0) |
| New customers churn more | EDA | Confirmed |

**Top Churn Drivers (SHAP Analysis):**
1. **HighRisk** (month-to-month + high charges)
2. **No Internet Service** (lower churn)
3. **Two-year Contract** (lower churn)
4. **Fiber Optic Internet** (higher churn)
5. **Tenure** (longer = less churn)

## Models & Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 0.81 | 0.68 | 0.53 | 0.59 |
| Pipeline (Scaled LR) | **0.81** | 0.67 | **0.55** | **0.61** |
| XGBoost | 0.79 | 0.62 | 0.52 | 0.57 |
| Random Forest | 0.79 | 0.65 | 0.47 | 0.55 |

> On imbalanced data, **Recall** and **F1-Score** matter more than accuracy — we want to catch as many churning customers as possible.

## Tech Stack

- **Python** — pandas, NumPy, scikit-learn, XGBoost
- **EDA & Visualization** — matplotlib, seaborn
- **Statistical Testing** — scipy (Chi-Square, T-Test)
- **Explainability** — SHAP (TreeExplainer)
- **Deployment** — Streamlit
- **ML Pipeline** — scikit-learn Pipeline with StandardScaler

## Project Structure

```
├── Telco-Customer-Churn.ipynb    # Full analysis notebook
├── app.py                         # Streamlit web application
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset
├── churn_model.pkl                # Trained XGBoost model
├── model_columns.pkl              # Feature column names
├── requirements.txt               # Python dependencies
└── README.md
```

## Quick Start

```bash
# Clone the repo
git clone https://github.com/Salehmsa/Telco-Customer-Churn.git
cd Telco-Customer-Churn

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

## Streamlit App Features

- 3-column layout with organized input sections (Demographics, Services, Billing)
- Real-time churn prediction with probability score
- Visual progress bar for churn risk
- Actionable business recommendations based on risk level
- Auto-calculated total charges

## What I Learned

- How to structure an end-to-end ML project from business problem to deployment
- Statistical hypothesis testing (Chi-Square, T-Test) to validate assumptions before modeling
- Feature engineering to create high-signal predictors (HighRisk, AvgMonthlySpend)
- Using SHAP for model explainability — crucial for business stakeholders
- Building interactive ML apps with Streamlit

---

Built by **Saleh Mahbub** | [GitHub](https://github.com/Salehmsa)
