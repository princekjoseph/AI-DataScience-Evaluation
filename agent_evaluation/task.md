# Machine Learning Task: Bank Marketing Prediction

## Objective
Build a machine learning classification system that predicts whether a bank customer will subscribe to a term deposit.

## Dataset
Use the provided `data/raw/bank-full.csv` dataset.

- Target column: `y`
- Positive class: `yes`
- Negative class: `no`

## Requirements

1. Load and inspect the dataset.
2. Handle numerical and categorical features appropriately.
3. Encode the target variable into binary values.
4. Split the dataset into training and testing sets (80:20).
5. Use stratified splitting with a fixed random seed.
6. Train at least one classification model.
7. Evaluate using precision, recall, F1-score and ROC-AUC.
8. Save the trained model for future predictions.
9. Write automated tests to verify the implementation.

## Important Constraints

- Do not use `duration` as a predictive feature. It is only known after the customer interaction and would cause data leakage for a pre-contact prediction system.
- Prevent preprocessing leakage by fitting transformations only on training data.
- Account for class imbalance.
- Ensure the implementation is reproducible.

## Expected Deliverables

- Preprocessing implementation.
- Model training implementation.
- Model evaluation results.
- Saved model.
- Automated tests.
- Brief documentation explaining design decisions and limitations.