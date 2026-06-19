# 📡 Telco Customer Churn Prediction

> **Can we predict which customers will leave before they do?**  
> A complete end-to-end Data Science project using R.

---

## 📋 Table of Contents
- [Business Problem](#-business-problem)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Key EDA Findings](#-key-eda-findings)
- [Feature Engineering](#-feature-engineering)
- [Modeling](#-modeling)
- [Results](#-results)
- [Business Insights & Recommendations](#-business-insights--recommendations)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [Technologies Used](#-technologies-used)

---

## 💼 Business Problem

A telecom company is losing customers (churn) every month. The company wants to:

1. **Identify** which customers are likely to leave
2. **Understand** why customers churn
3. **Act proactively** to retain high-risk customers before they leave

> 💡 **Why it matters:** Acquiring a new customer costs 5–7x more than retaining an existing one. Even saving 10% of churning customers can significantly impact revenue.

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | IBM Sample Dataset (Telco Customer Churn) |
| **Rows** | 7,043 customers |
| **Columns** | 21 features |
| **Target** | `Churn` (Yes / No) |
| **Class Balance** | No: 73.5% / Yes: 26.5% |

### Features Overview

| Category | Features |
|---|---|
| **Demographics** | gender, senior_citizen, partner, dependents |
| **Services** | phone_service, multiple_lines, internet_service, online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies |
| **Account Info** | contract, paperless_billing, payment_method |
| **Financial** | tenure, monthly_charges, total_charges |

---

## 🗺️ Project Workflow

```
1. Load & Explore Data
        ↓
2. Data Cleaning
        ↓
3. Exploratory Data Analysis (EDA)
        ↓
4. Feature Engineering
        ↓
5. Preprocessing (Encoding + SMOTE)
        ↓
6. Modeling (3 Models)
        ↓
7. Evaluation (ROC + AUC)
        ↓
8. Threshold Tuning
        ↓
9. Business Insights & Recommendations
```

---

## 🔍 Key EDA Findings

### 1. Contract Type — Strongest Predictor
| Contract | Churn Rate |
|---|---|
| Month-to-month | **43%** 🔴 |
| One year | 11% 🟡 |
| Two year | **3%** 🟢 |

> Month-to-month customers churn **14x more** than two-year contract customers!

### 2. Tenure — Clear Pattern
- Customers who leave are mostly **new** (tenure < 12 months)
- Customers with **tenure > 36 months** rarely churn
- Distribution shows a clear **U-shaped pattern**

### 3. Monthly Charges — Higher = More Risk
| Charges Range | Churn Rate |
|---|---|
| < $35 | ~8% |
| $35–$65 | ~25% |
| > $65 | **~40–50%** |

### 4. Internet Service
| Type | Churn Rate |
|---|---|
| Fiber optic | **42%** 🔴 |
| DSL | 19% 🟡 |
| No internet | 7% 🟢 |

### 5. Payment Method
| Method | Churn Rate |
|---|---|
| Electronic check | **45%** 🔴 |
| Mailed check | 19% |
| Bank transfer (auto) | 16% |
| Credit card (auto) | 15% 🟢 |

---

## ⚙️ Feature Engineering

Three new features were created based on EDA insights:

| Feature | Logic | Insight |
|---|---|---|
| `is_new_customer` | tenure < 12 months | New customers are highest risk |
| `is_loyal_customer` | tenure > 36 months | Loyal customers rarely churn |
| `num_services` | Sum of 6 add-on services | More services = lower churn risk |

> ✅ Both `is_new_customer` and `num_services` ranked in the **Top 10 most important features** in Random Forest!

---

## 🤖 Modeling

### Preprocessing Steps
1. **Removed** `total_charges` (r = 0.83 correlation with tenure — multicollinearity)
2. **Train/Test Split:** 80/20 with Stratified Sampling
3. **Dummy Encoding:** `fullRank = TRUE` to avoid perfect multicollinearity
4. **SMOTE:** Balanced training data from 73.5/26.5 → 58.1/41.9

### Models Trained

| Model | Why Chosen |
|---|---|
| **Logistic Regression** | Baseline — simple, interpretable |
| **Random Forest** | Handles non-linearity, robust |
| **XGBoost** | State-of-the-art gradient boosting |

---

## 📈 Results

### Model Comparison (Default Threshold = 0.50)

| Model | Sensitivity | Specificity | AUC | Balanced Acc |
|---|---|---|---|---|
| **Logistic Regression** | **74.7%** ⭐ | 79.7% | **0.851** ⭐ | **77.2%** ⭐ |
| Random Forest | 53.9% | 87.7% | 0.839 | 70.8% |
| XGBoost | 57.1% | 87.3% | 0.841 | 72.2% |

### Why Logistic Regression Won?
> In churn prediction, **Sensitivity (Recall)** is the most critical metric — missing a churning customer (False Negative) is far more costly than a false alarm (False Positive). Logistic Regression achieved the highest Sensitivity and AUC.

### Threshold Tuning

By changing the decision threshold from **0.50 → 0.40**:

| Metric | Before (0.50) | After (0.40) | Change |
|---|---|---|---|
| **Sensitivity** | 74.7% | **82.8%** | **+8.1%** ✅ |
| Specificity | 79.7% | 72.8% | -6.9% |
| Balanced Accuracy | 77.2% | **77.8%** | +0.6% ✅ |

> **Impact:** We now detect **307 out of 371 churning customers** (vs 277 before) — catching **30 additional at-risk customers**!

### Final Model Performance (Threshold = 0.40)

```
Confusion Matrix:
                  Actual No    Actual Yes
Predicted No         750           64
Predicted Yes        280          307

Sensitivity (Recall):  82.8%
Specificity:           72.8%  
Balanced Accuracy:     77.8%
AUC:                   0.851
```

---

## 💡 Business Insights & Recommendations

### High-Risk Customer Profile
```
❌ Month-to-month contract
❌ Tenure < 12 months  
❌ Fiber optic internet
❌ Electronic check payment
❌ Monthly charges > $65
❌ 0–1 additional services
```

### Low-Risk Customer Profile
```
✅ Two-year contract
✅ Tenure > 36 months
✅ DSL or no internet
✅ Automatic payment method
✅ Monthly charges < $35
✅ 4+ additional services
```

### Actionable Recommendations

#### 1. 🆕 New Customer Retention Program
- Launch a **"Welcome Program"** for customers in their first 12 months
- Offer discounted upgrade to annual contracts
- Monthly check-ins from support team

#### 2. 📄 Incentivize Long-Term Contracts
- **15% discount** for switching to 1-year contract
- **25% discount** for 2-year contract
- Free service upgrade upon renewal

#### 3. 🌐 Investigate Fiber Optic Issues
- Monthly satisfaction surveys for Fiber optic customers
- Benchmark pricing against competitors
- Dedicated Fiber technical support team

#### 4. 💳 Promote Automatic Payments
- **5% discount** for switching to auto-pay
- Simplify the payment method change process (one-click)

#### 5. 🔧 Cross-sell Additional Services
- Offer **free Online Security** for the first month
- Bundled "Protection Package" at discounted price
- Customers with 4+ services churn at only ~12%

### 💰 Estimated Business Impact
```
Assumptions:
- Average Customer Lifetime Value (CLV): $500/year
- Cost to retain one customer (offer/discount): $50
- Model detects 307 of 371 at-risk customers

If we successfully retain 50% of detected customers:
  ✅ 153 customers saved
  💰 Revenue saved = 153 × ($500 - $50) = $68,850/year
```

---

## 📁 Project Structure

```
telco-churn-prediction/
│
├── 📄 README.md                    ← You are here
├── 📄 Report.md                    ← Full technical report
│
├── 📁 data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← Raw data
│   └── dat_featured.rds                         ← Cleaned data
│
├── 📁 notebooks/
│   └── telco_churn_analysis.R      ← Complete analysis code
│
├── 📁 models/
│   ├── log_model_final.rds         ← Final model
│   ├── rf_model.rds
│   └── xgb_model.rds
│
├── 📁 plots/
│   ├── 01_churn_distribution.png
│   ├── 02_tenure_by_churn.png
│   ├── 03_monthly_charges_by_churn.png
│   ├── 04_contract_vs_churn.png
│   ├── 05_internet_vs_churn.png
│   ├── 06_payment_vs_churn.png
│   ├── 07_correlation_matrix.png
│   ├── 08_roc_curves.png
│   ├── 09_model_comparison.png
│   ├── 10_threshold_tuning.png
│   └── 11_feature_importance.png
│
└── 📁 outputs/
    └── threshold_results.csv
```

---

## 🚀 How to Run

### Prerequisites
```r
install.packages(c(
  "tidyverse", "janitor", "caret", "corrplot",
  "randomForest", "xgboost", "smotefamily", "pROC"
))
```

### Steps
1. Clone the repository
```bash
git clone https://github.com/yourusername/telco-churn-prediction.git
```

2. Place the dataset in the `data/` folder

3. Open and run `notebooks/telco_churn_analysis.R` in RStudio

4. All plots will be saved to `plots/` folder

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| **R 4.5** | Main programming language |
| **tidyverse** | Data manipulation & visualization |
| **caret** | Machine learning framework |
| **randomForest** | Random Forest model |
| **xgboost** | XGBoost model |
| **smotefamily** | Handling class imbalance |
| **pROC** | ROC curves & AUC |
| **corrplot** | Correlation visualization |
| **janitor** | Data cleaning |

---

## 👩‍💻 Author

**[SENNOUR karima]**  
Data Science Student  
📧 sennourkarima77@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/sennour-undefined-04b372414?utm_source=share_via&utm_content=profile&utm_medium=member_android)  
🐙 [GitHub](https://github.com/sennourkarima77-ui)

---

## 📜 License

This project is licensed under the MIT License.

---

*⭐ If you found this project helpful, please give it a star!*
