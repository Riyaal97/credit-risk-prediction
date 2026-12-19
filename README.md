# credit-risk-prediction
Predicting loan defaults with logistic regression, KNN and a decision tree, including PCA and grid search tuning (F1 0.81)

# Credit Risk Prediction

Predicts whether a borrower will default on a loan, using a public dataset of 32,581 loans.

## What I did
- Cleaned the data: filled missing values with the median, removed 165 duplicates, removed outliers (28,192 rows left)
- Compared logistic regression, KNN and a decision tree, with and without PCA
- Tuned the best model (decision tree) with grid search

## Result
The tuned decision tree reached an F1-score of 0.81 (up from 0.74).

## What went wrong and how I fixed it
- Accuracy hid a weak model, so I judged models on recall and F1 instead
- PCA made the decision tree worse (F1 0.74 to 0.64), so I kept the original features
- I checked whether scaling before the train/test split inflated my score. It did not.

## Files
- `credit_risk_model.py`: full code
- `credit_risk_dataset.csv`: data (Kaggle credit risk dataset)
