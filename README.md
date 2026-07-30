# Telco Customer Churn Prediction

Exploratory data analysis and classification pipeline predicting customer churn for a telecom company, comparing five classification models.

🔗 [View on Kaggle](https://www.kaggle.com/code/bekzhanborbekov/telco-churn-prediction-5-models-compared)

## Overview

Customer churn - customers leaving for a competitor - is one of the most costly problems for subscription-based businesses. This project analyzes the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 21 features) to identify the strongest churn drivers and build models that predict which customers are likely to leave.

## Data

- **Source:** IBM Telco Customer Churn dataset (Kaggle)
- **Size:** 7,043 rows, 21 columns
- **Target:** `Churn` (Yes/No), imbalanced ~73.5% / 26.5%

## Methodology

1. **EDA** - data inspection & cleaning, categorical and numeric features analyzed against churn, multicollinearity check
2. **Preprocessing** - one-hot encoding, stratified train/test split, feature scaling
3. **Modeling** - Logistic Regression, LDA, QDA, Naive Bayes, and KNN
4. **Evaluation** - Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices
5. **Threshold tuning** - adjusting the decision threshold of the best model beyond the default 0.5
6. **Model validation (resampling methods)**
    - KNN's `k` re-selected via `GridSearchCV` with 10-fold `StratifiedKFold` on the training set only, correcting an earlier leakage issue where `k` had been chosen by scanning F1 directly on the test set
    - Paired bootstrap (1,000 resamples) used to compute 95% confidence intervals for F1 across models, to check whether differences between top models are statistically meaningful or within noise

## Key Findings

- **Strongest churn drivers:** month-to-month contracts, electronic check payment, fiber optic internet, absence of tech support / online security, and low customer tenure
- **Best model at default threshold (F1):** QDA (0.610), closely followed by KNN (k=41, cross-validated, 0.593) and Logistic Regression (0.601)
- **Best overall result:** Logistic Regression with a tuned threshold (0.266) achieved F1 = 0.623 - the strongest result in the project, without changing the underlying model
- Logistic Regression had the highest ROC-AUC (0.843) among all models tested
- Bootstrap 95% CIs for QDA (F1: [0.571, 0.650]) and Logistic Regression (F1: [0.556, 0.646]) overlap substantially — the apparent QDA/Logistic Regression ranking is not statistically decisive given test set size

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` · `seaborn`

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook customer-churn-prediction.ipynb
```

Dataset: download `Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in the project root.
