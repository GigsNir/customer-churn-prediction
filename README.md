# Customer churn prediction

How do customer tenure, monthly charges and contract length relate to churn? This Python project explores 1,000 customer records and fits a linear regression baseline to a binary churn indicator.

**883 of 1,000 customers (88.3%)** are labelled as having churned. A classifier that always predicts churn would reach 88.3% accuracy on the full dataset. This imbalance makes accuracy alone a poor measure of predictive value.

## Explore the project

1. [Exploratory analysis](EDA.ipynb) compares customer groups using histograms, count plots and a correlation heatmap.
2. [Prediction notebook](churn_prediction.ipynb) encodes gender and contract type, adds age, tenure and monthly charges, and standardizes features using training data. It fits a linear model on 80% of the records and computes mean squared error and R² on the remaining 20%.
3. [Customer data](customer_churn_data.csv) contains ten columns, including the target Churn. CustomerID is excluded from the model.

## Run locally

From the repository directory on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Run each notebook from top to bottom. The prediction notebook generates scaler.pkl locally. Inspect mse and r_squared in the final evaluation cell. The random split varies between runs.

## Interpretation

Linear regression can produce scores outside the 0–1 range. Treat these as exploratory scores. A follow-up experiment could compare logistic regression with a majority-class baseline using a stratified split and report precision and recall for both classes.
