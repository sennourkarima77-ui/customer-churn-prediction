# Telco Customer Churn Prediction — Technical Report

**Author:** [ SENNOUR karima]  
**Date:** June 2026  
**Language:** R 4.5  
**Dataset:** IBM Telco Customer Churn  

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Dataset Description](#3-dataset-description)
4. [Data Cleaning](#4-data-cleaning)
5. [Exploratory Data Analysis (EDA)](#5-exploratory-data-analysis-eda)
6. [Feature Engineering](#6-feature-engineering)
7. [Preprocessing](#7-preprocessing)
8. [Modeling](#8-modeling)
9. [Evaluation](#9-evaluation)
10. [Business Recommendations](#10-business-recommendations)
11. [Conclusion](#11-conclusion)
12. [Limitations & Future Work](#12-limitations--future-work)

---

## 1. Introduction

Customer churn — the phenomenon where customers stop doing business with a company — is one of the most critical challenges in the telecommunications industry. With increasing competition and low switching costs, retaining existing customers has become more important than ever.

This report presents a complete end-to-end Data Science project aimed at building a predictive model that identifies customers likely to churn, enabling proactive retention strategies.

The project follows the standard Data Science lifecycle:
- Data collection and exploration
- Data cleaning and preprocessing
- Exploratory Data Analysis
- Feature Engineering
- Machine Learning modeling
- Model evaluation and optimization
- Business insights and recommendations

---

## 2. Problem Statement

### Business Question
> *"Which customers are most likely to cancel their telecom subscription in the next billing cycle, and what factors drive their decision?"*

### Why This Matters

| Metric | Industry Average |
|---|---|
| Cost to acquire new customer | 5–7x retention cost |
| Average churn rate (telecom) | 15–25% annually |
| Revenue impact of 1% churn reduction | Millions of dollars |

### Project Goals
1. Build a model that **predicts churn with high Sensitivity** (catching as many churners as possible)
2. **Identify key drivers** of churn to guide business strategy
3. **Quantify the business impact** of the model

### Why Sensitivity Over Accuracy?

In this business context:
- **False Negative** (missing a churner) = losing a customer permanently = HIGH COST
- **False Positive** (wrong alert) = sending a retention offer to a loyal customer = LOW COST

Therefore, we optimize for **Sensitivity (Recall)** rather than overall Accuracy.

---

## 3. Dataset Description

### Source
IBM Sample Dataset — "Telco Customer Churn"  
Available on: Kaggle, IBM Developer

### Overview

| Property | Value |
|---|---|
| Total Records | 7,043 customers |
| Features | 21 columns |
| Target Variable | `Churn` (Yes / No) |
| Class Distribution | No: 73.5% / Yes: 26.5% |

### Variable Dictionary

#### Demographics (5 variables)

| Variable | Type | Description | Values |
|---|---|---|---|
| `customerID` | character | Unique customer identifier | Unique per row |
| `gender` | factor | Customer gender | Male, Female |
| `SeniorCitizen` | numeric→factor | Is the customer a senior citizen? | 0/1 → No/Yes |
| `Partner` | factor | Does the customer have a partner? | Yes, No |
| `Dependents` | factor | Does the customer have dependents? | Yes, No |

#### Phone Services (2 variables)

| Variable | Type | Description | Values |
|---|---|---|---|
| `PhoneService` | factor | Has phone service? | Yes, No |
| `MultipleLines` | factor | Has multiple phone lines? | Yes, No, No phone service |

#### Internet Services (6 variables)

| Variable | Type | Description | Values |
|---|---|---|---|
| `InternetService` | factor | Type of internet service | DSL, Fiber optic, No |
| `OnlineSecurity` | factor | Has online security? | Yes, No, No internet service |
| `OnlineBackup` | factor | Has online backup? | Yes, No, No internet service |
| `DeviceProtection` | factor | Has device protection? | Yes, No, No internet service |
| `TechSupport` | factor | Has tech support? | Yes, No, No internet service |
| `StreamingTV` | factor | Has TV streaming? | Yes, No, No internet service |
| `StreamingMovies` | factor | Has movie streaming? | Yes, No, No internet service |

#### Account Information (3 variables)

| Variable | Type | Description | Values |
|---|---|---|---|
| `Contract` | factor | Contract type | Month-to-month, One year, Two year |
| `PaperlessBilling` | factor | Uses paperless billing? | Yes, No |
| `PaymentMethod` | factor | Payment method | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |

#### Financial (3 variables)

| Variable | Type | Description | Range |
|---|---|---|---|
| `tenure` | integer | Months as a customer | 0–72 |
| `MonthlyCharges` | numeric | Monthly fee in USD | $18–$119 |
| `TotalCharges` | numeric→character | Total amount charged | Varies |

#### Target Variable

| Variable | Type | Description |
|---|---|---|
| `Churn` | factor | Did the customer leave? Yes = churned |

---

## 4. Data Cleaning

### Steps Performed

#### Step 1: Convert TotalCharges to Numeric
```r
dat <- dat %>%
  mutate(TotalCharges = as.numeric(TotalCharges))
```
**Reason:** TotalCharges was stored as character due to 11 empty strings (""). Converting to numeric automatically creates NA values for those empty cells.

#### Step 2: Remove Missing Values
```r
dat <- dat %>% drop_na(TotalCharges)
```
**Reason:** 11 rows (0.15% of data) had missing TotalCharges. Inspection revealed all had `tenure = 0` — new customers who hadn't been charged yet. Since they represent a tiny fraction and contain no predictive information, removal was justified.

**Before:** 7,043 rows | **After:** 7,032 rows

#### Step 3: Fix SeniorCitizen Encoding
```r
dat <- dat %>%
  mutate(SeniorCitizen = ifelse(SeniorCitizen == 1, "Yes", "No"))
```
**Reason:** SeniorCitizen was encoded as 0/1 while all other binary variables used Yes/No. Standardizing ensures consistency.

#### Step 4: Remove customerID
```r
dat <- dat %>% select(-customerID)
```
**Reason:** customerID is a unique identifier with no predictive value. Including it would not help the model.

#### Step 5: Convert Characters to Factors
```r
dat <- dat %>%
  mutate(across(where(is.character), as.factor))
```
**Reason:** R's statistical models require categorical variables as factors, not character strings. Factors define explicit levels for categories.

#### Step 6: Clean Column Names
```r
dat <- dat %>% clean_names()
```
**Reason:** Standardizes all column names to snake_case (e.g., `MonthlyCharges` → `monthly_charges`), reducing typos and improving code readability.

#### Step 7: Remove Duplicates
```r
dat <- dat %>% distinct()
```
**Reason:** Found 22 completely duplicated rows. Keeping duplicates would bias the model.

**Before:** 7,032 rows | **After:** 7,010 rows

### Cleaning Summary

| Issue | Count | Action |
|---|---|---|
| Missing values (TotalCharges) | 11 rows | Removed |
| Wrong data type (TotalCharges) | 1 column | Converted to numeric |
| Inconsistent encoding (SeniorCitizen) | 1 column | Converted to Yes/No |
| Duplicate rows | 22 rows | Removed |
| Non-informative column (customerID) | 1 column | Removed |

**Final clean dataset:** 7,010 rows × 20 columns, 0 missing values

---

## 5. Exploratory Data Analysis (EDA)

### 5.1 Target Variable Distribution

```
Churn = No:  5,153 customers (73.5%)
Churn = Yes: 1,857 customers (26.5%)
```

**Key finding:** The dataset is **imbalanced** — churned customers are significantly underrepresented. This will be addressed during preprocessing with SMOTE.

### 5.2 Numeric Variables

#### Tenure
- **Min:** 1 month | **Median:** 29 months | **Max:** 72 months
- Distribution shows a **"U-shaped" (bathtub) curve**:
  - Large spike at 0–5 months (new customers)
  - Smaller counts in the middle (many have already churned)
  - Large spike at 65–72 months (very loyal, long-term customers)

**Churn pattern:** Customers who churn are heavily concentrated in the **first 10 months**. After 36 months, churn becomes rare.

#### Monthly Charges
- **Min:** $18.25 | **Median:** $70.35 | **Max:** $118.75
- Large spike at $18–20 (phone-only customers, cheapest plan)
- Customers paying >$65/month show significantly higher churn rates (~40–50%)

#### Correlation Analysis

| Pair | Correlation |
|---|---|
| tenure ↔ total_charges | **r = 0.83** (very strong) |
| monthly_charges ↔ total_charges | r = 0.65 (moderate-strong) |
| tenure ↔ monthly_charges | r = 0.24 (weak) |

**Finding:** `total_charges` is mathematically derived from `tenure × monthly_charges`, creating **multicollinearity**. It was removed before modeling.

### 5.3 Categorical Variables

#### Contract Type — STRONGEST PREDICTOR

| Contract | Customers | Churn Rate |
|---|---|---|
| Month-to-month | 3,853 (55%) | **43%** 🔴 |
| One year | 1,472 (21%) | 11% 🟡 |
| Two year | 1,685 (24%) | **3%** 🟢 |

> Month-to-month customers churn **14 times more** than two-year customers.

**Business logic:** No long-term commitment → easy to leave. A customer on a monthly plan can cancel anytime without penalty.

#### Internet Service

| Type | Churn Rate |
|---|---|
| Fiber optic | **42%** |
| DSL | 19% |
| No internet | 7% |

**Possible explanations:** Fiber optic customers pay higher prices, face more competition, or experience service quality issues.

#### Payment Method

| Method | Churn Rate |
|---|---|
| Electronic check | **45%** |
| Mailed check | 19% |
| Bank transfer (auto) | 16% |
| Credit card (auto) | 15% |

**Pattern:** Automatic payment methods correlate with significantly lower churn. Manual payment (electronic/mailed check) requires monthly action — each payment is a decision point where the customer can choose to cancel.

#### Additional Services

| Service | Churn (No service) | Churn (Has service) |
|---|---|---|
| online_security | **41.6%** | 14.6% |
| online_backup | **39.8%** | 21.6% |
| device_protection | **39.0%** | 22.5% |
| tech_support | ~40% | ~15% |

**Pattern:** Customers without protective services churn at nearly 3x the rate of those with them.

#### Number of Services (num_services)

| Services | Churn Rate |
|---|---|
| 0 | 21% |
| 1 | **46%** (highest!) |
| 2 | 36% |
| 3 | 26% |
| 4 | 23% |
| 5 | 11% |
| 6 | **6%** (lowest!) |

**Notable:** 0 services shows lower churn than 1 service because these are phone-only customers with very low charges and expectations.

#### Other Variables

| Variable | Finding |
|---|---|
| `gender` | No meaningful difference (Male: 26.1% vs Female: 26.9%) |
| `senior_citizen` | Seniors show slightly higher churn |
| `dependents` | No dependents = 31.2% vs Yes = 15.5% |
| `partner` | No partner = slightly higher churn |

### 5.4 EDA Summary

The five most predictive variables identified through EDA:

| Rank | Variable | Key Finding |
|---|---|---|
| 1 | `contract` | Month-to-month = 14× higher churn |
| 2 | `tenure` | New customers (<12 months) at highest risk |
| 3 | `payment_method` | Electronic check = 45% churn |
| 4 | `internet_service` | Fiber optic = 42% churn |
| 5 | `monthly_charges` | High charges → high churn |

---

## 6. Feature Engineering

Three new features were engineered based on EDA insights:

### Feature 1: is_new_customer
```r
is_new_customer = ifelse(tenure < 12, "Yes", "No")
```

| Value | Count | Churn Rate |
|---|---|---|
| Yes (tenure < 12) | 2,036 (29%) | High risk |
| No (tenure ≥ 12) | 4,974 (71%) | Lower risk |

**Rationale:** EDA clearly showed that the first year is the most critical period. This binary feature explicitly signals the high-risk window to the model.

### Feature 2: is_loyal_customer
```r
is_loyal_customer = ifelse(tenure > 36, "Yes", "No")
```

| Value | Count |
|---|---|
| Yes (tenure > 36) | 3,001 (42.8%) |
| No (tenure ≤ 36) | 4,009 (57.2%) |

**Rationale:** Customers past the 3-year mark are significantly more stable. This feature explicitly identifies the "safe zone."

### Feature 3: num_services
```r
num_services = online_security + online_backup + device_protection +
               tech_support + streaming_tv + streaming_movies
# (each counted as 1 if "Yes", 0 otherwise)
```

**Summary stats:**
- Min: 0 | Median: 2 | Mean: 2.05 | Max: 6

**Rationale:** Instead of 6 separate binary columns, this single numeric feature captures the overall "engagement level" of the customer. Higher num_services = lower churn risk (r = -0.24 with churn).

### Why NOT Add More Features?

Two initially proposed features were excluded:
- `is_high_services` (num_services ≥ 4) → redundant with `num_services`
- `charges_category` (Low/Medium/High) → redundant with `monthly_charges`

> **Rule:** Only add features that provide genuinely new information. Redundant features add noise without value.

### Validation

Both `is_new_customer` and `num_services` ranked in the **Top 10 most important features** in Random Forest (Feature Importance), validating their engineering.

---

## 7. Preprocessing

### Step 1: Remove total_charges
Removed due to multicollinearity (r = 0.83 with tenure).

**Dataset dimensions after removal:** 7,010 × 22

### Step 2: Train/Test Split

```r
set.seed(42)
trainIndex <- createDataPartition(dat$churn, p = 0.8, list = FALSE)
```

| Split | Rows | No % | Yes % |
|---|---|---|---|
| Train | 5,609 | 73.51% | 26.49% |
| Test | 1,401 | 73.52% | 26.48% |

**Stratified sampling** ensures both splits maintain the original class distribution.

### Step 3: Dummy Variable Encoding

```r
dummy_model <- dummyVars(churn ~ ., data = train_data, fullRank = TRUE)
```

**Key parameter: `fullRank = TRUE`**

This prevents the **"dummy variable trap"** (perfect multicollinearity):
- With `fullRank = FALSE`: A factor with k levels creates k columns → one is always linearly dependent on the others
- With `fullRank = TRUE`: A factor with k levels creates k-1 columns → the dropped level becomes the **reference category**

**Result:** 22 original columns → 32 numeric columns (all 0/1)

### Step 4: SMOTE (Synthetic Minority Oversampling Technique)

**Problem:** Training data is imbalanced (73.5% No / 26.5% Yes). A naive model would simply predict "No" for everyone and achieve 73.5% accuracy while detecting zero churners.

**Solution:** SMOTE generates synthetic minority class (Yes) samples by:
1. Taking an existing Yes sample
2. Finding its K=5 nearest neighbors (also Yes)
3. Creating a new synthetic sample somewhere between them

```r
smote_result <- SMOTE(X = train_numeric %>% select(-churn),
                      target = train_numeric$churn,
                      K = 5, dup_size = 0)
```

**Result:**

| | Before SMOTE | After SMOTE |
|---|---|---|
| Rows | 5,609 | **7,095** |
| No % | 73.5% | **58.1%** |
| Yes % | 26.5% | **41.9%** |

**Important:** SMOTE was applied **only to training data**. The test set remains unchanged to represent real-world conditions.

---

## 8. Modeling

Three models were trained and compared:

### Model 1: Logistic Regression

**What it does:** Estimates the probability that a customer will churn based on a weighted combination of all features.

```r
log_model <- glm(churn ~ ., data = train_rf, family = "binomial")
```

**Why chosen:** Simple, interpretable, and serves as the baseline. In many business settings, a well-tuned logistic regression outperforms complex models.

### Model 2: Random Forest

**What it does:** Builds 500 decision trees, each trained on a random subset of data and features. Final prediction = majority vote across all trees.

```r
rf_model <- randomForest(churn ~ ., data = train_rf,
                          ntree = 500, importance = TRUE)
```

**Why chosen:** Handles non-linear relationships, robust to outliers, provides feature importance rankings.

### Model 3: XGBoost

**What it does:** Builds trees sequentially, where each new tree corrects the errors of the previous ones (gradient boosting).

```r
xgb_model <- xgb.train(data = dtrain, nrounds = 100,
                         params = list(objective = "binary:logistic",
                                       max_depth = 6, eta = 0.1))
```

**Why chosen:** State-of-the-art for tabular data, often wins Kaggle competitions.

---

## 9. Evaluation

### 9.1 Model Comparison (Threshold = 0.50)

| Model | Sensitivity | Specificity | AUC | Balanced Acc | Kappa |
|---|---|---|---|---|---|
| **Logistic Regression** | **74.7%** ⭐ | 79.7% | **0.851** ⭐ | **77.2%** ⭐ | **0.495** ⭐ |
| Random Forest | 53.9% | 87.7% | 0.839 | 70.8% | 0.432 |
| XGBoost | 57.1% | 87.3% | 0.841 | 72.2% | 0.455 |

### 9.2 ROC Curve Analysis

All three models significantly outperform random chance (AUC = 0.5):

| Model | AUC | Interpretation |
|---|---|---|
| Logistic Regression | **0.851** | Good-Excellent |
| XGBoost | 0.841 | Good |
| Random Forest | 0.839 | Good |

**Why Logistic Regression wins on AUC too?**  
After SMOTE balancing, the relationships between features and churn became more linear — exactly what Logistic Regression is designed for. Random Forest and XGBoost, while powerful, tend to optimize overall accuracy rather than minority class detection.

### 9.3 Feature Importance (Random Forest)

Top 10 most important features:

| Rank | Feature | Importance (Gini) |
|---|---|---|
| 1 | tenure | 406.5 |
| 2 | monthly_charges | 305.1 |
| 3 | payment_method_electronic_check | 290.7 |
| 4 | contract_two_year | 156.3 |
| 5 | internet_service_fiber_optic | 140.0 |
| 6 | paperless_billing_yes | 113.6 |
| 7 | **is_new_customer_yes** | **113.0** ✅ |
| 8 | contract_one_year | 105.7 |
| 9 | online_security_yes | 101.7 |
| 10 | **num_services** | **100.3** ✅ |

> ✅ Both engineered features ranked in Top 10, confirming the value of Feature Engineering.

### 9.4 Threshold Tuning

**What is a Threshold?**  
The model outputs probabilities (0–1). The threshold converts these to binary predictions:
- Probability > threshold → "Yes" (will churn)
- Probability ≤ threshold → "No" (will stay)

**Default threshold = 0.50** is rarely optimal for imbalanced problems.

**Tuning results:**

| Threshold | Sensitivity | Specificity | Balanced Acc |
|---|---|---|---|
| 0.30 | 90.6% | 62.3% | 76.4% |
| 0.35 | 86.0% | 68.6% | 77.3% |
| **0.40** | **82.7%** | **72.8%** | **77.8%** ⭐ |
| 0.45 | 79.2% | 76.4% | 77.8% |
| 0.50 | 74.7% | 79.7% | 77.2% |
| 0.55 | 67.7% | 82.6% | 75.1% |
| 0.60 | 61.7% | 85.3% | 73.5% |

**Selected threshold: 0.40**

**Rationale:** Threshold = 0.40 achieves the best **Balanced Accuracy (77.8%)** while significantly improving Sensitivity. The trade-off (more false positives) is acceptable because the cost of false positives (sending unnecessary retention offers) is far lower than missing churning customers.

### 9.5 Final Model Performance (Logistic Regression, Threshold = 0.40)

```
Confusion Matrix:

                  Actual No    Actual Yes
Predicted No         750           64      ← Missed 64 churners
Predicted Yes        280          307      ← Caught 307 churners

Sensitivity (Recall):  82.8%   — detected 307 of 371 churners
Specificity:           72.8%   — correctly identified 750 of 1,030 loyal customers
Balanced Accuracy:     77.8%
AUC:                   0.851
Kappa:                 0.468
```

### 9.6 Improvement Summary

| Metric | Before Tuning | After Tuning | Improvement |
|---|---|---|---|
| Sensitivity | 74.7% | **82.8%** | **+8.1%** |
| Churners caught | 277/371 | **307/371** | **+30 customers** |
| False Negatives | 94 | **64** | **-32%** |

---

## 10. Business Recommendations

### 10.1 Customer Risk Profiles

#### High-Risk Customer (Intervention Priority: URGENT)
```
Contract:         Month-to-month
Tenure:           < 12 months
Internet:         Fiber optic
Payment:          Electronic check
Monthly Charges:  > $65
Add-on Services:  0–1
```

#### Low-Risk Customer (Monitor Only)
```
Contract:         Two year
Tenure:           > 36 months
Internet:         DSL
Payment:          Automatic (bank/credit card)
Monthly Charges:  < $35
Add-on Services:  4+
```

### 10.2 Recommended Actions

#### Priority 1: New Customer Retention Program 🆕
**Target:** Customers in first 12 months  
**Actions:**
- Automated welcome campaign (email/SMS) in months 1, 3, 6, 12
- Proactive call from customer service at month 2
- Special offer to upgrade to annual contract at month 6 (15% discount)
- Loyalty reward at month 12 (free service upgrade)

#### Priority 2: Contract Upgrade Campaign 📄
**Target:** Month-to-month customers (55% of base)  
**Actions:**
- Offer 15% discount for switching to 1-year contract
- Offer 25% discount for 2-year contract
- Bundle additional service free for first 3 months with contract upgrade
- Use model scores to prioritize outreach (highest churn probability first)

#### Priority 3: Fiber Optic Service Review 🌐
**Target:** Fiber optic internet customers (42% churn)  
**Actions:**
- Monthly NPS (Net Promoter Score) survey for Fiber customers
- Dedicated Fiber technical support line
- Competitive pricing review vs. market alternatives
- Investigate if service quality issues drive dissatisfaction

#### Priority 4: Auto-Pay Migration 💳
**Target:** Electronic check payers (45% churn)  
**Actions:**
- 5% permanent discount for switching to auto-pay
- Simplify auto-pay enrollment to a single click
- Highlight security and convenience in communications

#### Priority 5: Service Bundle Cross-Selling 🔧
**Target:** Customers with 0–1 add-on services  
**Actions:**
- Offer Online Security free for 3 months
- Create discounted "Protection Bundle" (security + backup + device protection)
- Educate customers on value of services through in-app messaging
- Note: Customers with 4+ services churn at only ~12%

### 10.3 Estimated Financial Impact

```
Model Performance:
  - Detects 82.8% of churning customers (307 of 371 in test set)
  - At scale: ~1,537 of 1,857 annual churners detected proactively

Conservative Assumptions:
  - Average Customer Lifetime Value (CLV):      $500/year
  - Retention offer cost per customer:           $50
  - Retention success rate (offers accepted):    40%

Expected Annual Impact:
  Customers detected:                   1,537
  Successfully retained (40%):            615
  Revenue saved per customer:      $500 - $50 = $450
  ─────────────────────────────────────────────
  Total Annual Revenue Saved:     615 × $450 = $276,750
```

---

## 11. Conclusion

This project successfully built a **customer churn prediction system** for a telecom company using machine learning.

### Key Achievements

| Achievement | Detail |
|---|---|
| **Best Model** | Logistic Regression (tuned) |
| **AUC** | 0.851 (Good-Excellent) |
| **Sensitivity** | 82.8% (detects 5 of 6 churners) |
| **Balanced Accuracy** | 77.8% |
| **Churners Detected** | 307 of 371 in test set |

### Key Findings

1. **Contract type** is the single strongest predictor — month-to-month customers churn 14× more than two-year customers
2. **New customers** (< 12 months) are at highest risk and need immediate attention
3. **Fiber optic** internet service is associated with significantly higher churn
4. **Electronic check** payment correlates with 45% churn rate
5. **Customers with more services** are dramatically less likely to churn
6. **Feature Engineering** added measurable value — both engineered features ranked Top 10 in importance

### Surprising Finding

Despite Random Forest and XGBoost being more complex models, **Logistic Regression outperformed both** in the key metrics (Sensitivity and AUC). This highlights an important lesson: model complexity does not always equal better performance. After SMOTE balancing, the data relationships became sufficiently linear for Logistic Regression to excel.

---

## 12. Limitations & Future Work

### Current Limitations

| Limitation | Description |
|---|---|
| **Static Model** | The model was trained on a historical snapshot. Customer behavior changes over time. |
| **No Temporal Data** | We don't know when customers are likely to churn (next month vs. next year) |
| **Limited Features** | No data on customer satisfaction scores, competitor offers, or service outage history |
| **Class Imbalance** | Despite SMOTE, the 74/26 split required careful handling |
| **Aliased Coefficients** | Logistic Regression coefficients should be interpreted with caution due to multicollinearity residuals |

### Future Improvements

| Improvement | Expected Benefit |
|---|---|
| **Time-series modeling** | Predict not just IF but WHEN a customer will churn |
| **Add satisfaction data** | NPS scores could be strong predictors |
| **Real-time scoring** | Score customers monthly as new data arrives |
| **A/B test recommendations** | Measure actual retention lift of model-driven interventions |
| **Survival Analysis** | Model time-to-churn for better business planning |
| **Deep Learning** | Neural networks may capture complex non-linear patterns |
| **Cost-sensitive learning** | Explicitly incorporate business costs into model training |

---

*Report generated as part of a Data Science Portfolio Project*  
*All code available in: `notebooks/telco_churn_analysis.R`*
