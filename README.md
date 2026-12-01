<picture><source media="(prefers-color-scheme: dark)" srcset="https://nextwork.ai/static/nextwork-logo-paper.svg" /><img src="https://nextwork.ai/static/nextwork-logo-leather.svg" alt="NextWork" width="300" /></picture>

# Predict Customer Churn with ML

**Project Link:** [View Project](https://nextwork.ai/projects/20f9f157-6bd7-4bc4-98db-b2403808a088)

**Author:** Tshepiso Benedict

---

## Overview

Customer churn, when customers stop using a service, is expensive for subscription businesses: keeping an existing customer usually costs far less than winning a new one. This project uses the **IBM Telco Customer Churn** dataset to build machine learning models that predict whether a customer is likely to leave, and identifies which customer characteristics are most linked to churn.

Three classification models are trained and compared: **Logistic Regression**, **Decision Tree**, and **Random Forest**. The best model is then used in a simple helper function that predicts churn for a new customer.

## Dataset

- **Source:** [Telco Customer Churn (Kaggle / IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers × 21 columns
- **Target:** `Churn` (Yes / No)
- **Class balance:** 5,174 stayed (73.5%) vs 1,869 churned (26.5%)

| Feature group | Columns |
|---|---|
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account info | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

## Project Workflow

1. **Load & inspect** – check shape, data types, missing values and the churn split.
2. **Exploratory analysis** – plot the churn distribution and churn by tenure.
3. **Cleaning**
   - Drop the `customerID` column (an identifier, not a predictor).
   - Map `Churn` to `1` (Yes) / `0` (No).
   - Convert `TotalCharges` from text to numeric and fill its 11 missing values with the median (these are new customers with 0 tenure).
4. **Encoding** – one-hot encode categorical columns with `pd.get_dummies(drop_first=True)` → 31 columns. All 7,043 customers are kept.
5. **Train/test split** – 80/20 split, stratified on `Churn` (5,634 train / 1,409 test, 26.54% churn in both).
6. **Modelling** – train Logistic Regression, Decision Tree and Random Forest.
7. **Evaluation** – compare accuracy, precision, recall and ROC-AUC, plus ROC curves.
8. **Feature importance** – rank the features the Decision Tree relied on most.
9. **Prediction function** – `predict_churn()` scores a new customer.

## Exploratory Analysis

![Churn distribution and churn by tenure](images/churn_distribution.png)

- About **1 in 4 customers churned**, so the classes are imbalanced. Accuracy alone can be misleading, which is why precision, recall and ROC-AUC are also reported.
- Churn is **heavily concentrated among new customers** (low tenure). Customers who stay past the first year or so are much less likely to leave.

## Results

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.8041 | 0.6551 | **0.5535** | 0.8425 |
| Decision Tree (max depth 5) | 0.7942 | 0.6296 | 0.5455 | 0.8284 |
| **Random Forest** (100 trees, max depth 10) | **0.8070** | **0.6711** | 0.5348 | **0.8427** |

![Model comparison and ROC curves](images/model_comparison.png)

**Random Forest and Logistic Regression are effectively tied.** Random Forest has the highest ROC-AUC (0.8427 vs 0.8425), accuracy and precision, while Logistic Regression catches slightly more churners (higher recall). Logistic Regression is simpler and easier to explain, so it is used as the default model in the prediction function.

The Decision Tree is close behind (ROC-AUC 0.828). An unlimited tree overfit the training data and scored only 0.661, so its depth was capped at 5. That one change brought it almost level with the other two models.

The main weakness across all models is **recall on churners**: the best models correctly flag only about 53–55% of customers who actually churn. For a retention team, missing a churner is usually more costly than a false alarm, so improving recall is the main next step (see below).

## Key Churn Drivers

![Top 15 features - Decision Tree](images/feature_importance.png)

Top features from the Decision Tree:

| Rank | Feature | Importance |
|---|---|---|
| 1 | `tenure` | 0.421 |
| 2 | `InternetService_Fiber optic` | 0.358 |
| 3 | `TotalCharges` | 0.047 |
| 4 | `PaymentMethod_Electronic check` | 0.037 |
| 5 | `MultipleLines_Yes` | 0.024 |
| 6 | `OnlineSecurity_No internet service` | 0.021 |
| 7 | `Contract_Two year` | 0.020 |
| 8 | `StreamingMovies_No internet service` | 0.017 |
| 9 | `MonthlyCharges` | 0.017 |
| 10 | `TechSupport_Yes` | 0.013 |

**Takeaways**

- **Tenure and fiber optic internet dominate.** Together they account for almost 80% of the tree's decisions.
- **New customers** are the most likely to leave, so the first months are the key window for retention efforts.
- **Fiber optic internet** customers stand out as a higher-risk group, which is worth investigating for pricing or service quality.
- **Electronic check** payers and customers **without a two-year contract** also show up as risk signals.
- Note: these importances come from a single depth-limited tree. They show what that tree relied on, not cause and effect.

## Predicting Churn for a New Customer

The notebook includes a helper function that takes a dictionary of customer features and returns a prediction from the Logistic Regression model:

```python
example_customer = {
    'tenure': 2,
    'MonthlyCharges': 80.0,
    'TotalCharges': 160.0,
    'Contract_Two year': 0,
    'Contract_One year': 0,
    'InternetService_Fiber optic': 1,
}

result = predict_churn(example_customer)
# Prediction: Will Churn
# Churn Probability: 62.90%
# Confidence: 62.90%
```

A new, month-to-month, fiber optic customer paying a high monthly bill is predicted to churn — consistent with the patterns found in the analysis. Any feature not supplied defaults to `0`.

## Tech Stack

- **Python** (Jupyter Notebook)
- **pandas**, **NumPy** – data handling
- **Matplotlib**, **Seaborn** – visualisation
- **scikit-learn** – `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, train/test split and evaluation metrics

## How to Run

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
3. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in the project folder.
4. Update the file path in the data-loading cell:
   ```python
   df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
   ```
5. Open and run the notebook:
   ```bash
   jupyter notebook churn_prediction.ipynb
   ```

## Project Structure

```
├── churn_prediction.ipynb     # Full analysis and modelling notebook
├── images/                    # Charts used in this README
│   ├── churn_distribution.png
│   ├── roc_curve_lr_vs_dt.png
│   ├── feature_importance.png
│   └── model_comparison.png
└── README.md
```

## Next Steps

- **Handle class imbalance** – use `class_weight='balanced'` or SMOTE to improve recall on churners.
- **Tune the decision threshold** – lowering it from 0.5 would catch more churners at the cost of more false alarms.
- **Scale numeric features** – standardising `tenure`, `MonthlyCharges` and `TotalCharges` usually helps Logistic Regression.
- **Tune hyperparameters** – grid-search `max_depth` and other settings for the Decision Tree and Random Forest instead of picking them by hand.
- **Use cross-validation** for more reliable performance estimates than a single split.
- **Try gradient boosting** models such as XGBoost or LightGBM.
