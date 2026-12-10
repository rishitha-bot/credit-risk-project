# Credit Risk & Loan Default Prediction

Predicting which loan applicants will default, using the Home Credit Default Risk dataset (300k+ applicants, 6 relational tables).

## Problem
Binary classification: predict `TARGET` (1 = payment difficulties). Only ~8% of applicants default, so the data is highly imbalanced and ROC-AUC is used instead of accuracy.

## Approach
1. EDA: default rate, missing values, age, education and gender patterns
2. Baseline: logistic regression
3. Feature engineering from 6 tables: bureau, previous applications, installments, POS cash, credit card, plus ratio features
4. Model: LightGBM with class-imbalance weighting, evaluated with 5-fold cross-validation

## Results
| Stage | ROC-AUC |
|---|---|
| Logistic regression baseline | 0.7485 |
| LightGBM, application table only | 0.7612 |
| + bureau | 0.7641 |
| + ratio features | 0.7716 |
| + previous applications | 0.7734 |
| + installments | 0.7786 |
| + POS cash | 0.7809 |
| + credit card (sparse columns kept) | 0.7823 |
| **5-fold CV (final)** | **0.7812 ± 0.0035** |

## Key findings
- Default rate falls steadily with age: ~11.5% (20-30) to ~4.9% (60-70)
- Lower education levels default more often (10.9% vs 5.4% for higher education)
- Ratio features (credit/income, annuity/income, external score combinations) gave the largest single gain
- 10 of the top 15 features by gain are engineered, led by `EXT_SOURCE_MEAN`, `CREDIT_TERM` and `INST_LATE_RATIO`, drawn from the main table, bureau, previous applications, installments and POS cash
- `EXT_SOURCE_MEAN` alone carries roughly 6x the gain of the next feature
- A 60% missing-value filter was silently removing the credit card features; relaxing it fixed this (+0.0014 AUC)

## Charts
![Default rate by age](age_default_rate.png)
![Feature importance](feature_importance.png)

## Tech
Python, pandas, scikit-learn, LightGBM

## Next steps
Optuna tuning, SHAP explainability, cost-based approval threshold, FastAPI + Streamlit deployment

## Data
Download from the Kaggle competition "Home Credit Default Risk" and place the CSV files in a `data/` folder.
