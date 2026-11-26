# Task: Implement a Bank Marketing Prediction System

Act as an independent machine learning developer.

Implement a complete machine learning classification system using the dataset:

`data/raw/bank-full.csv`

Read the task requirements in `agent_evaluation/task.md`.

## Instructions

1. Create your implementation inside a new folder named `agent_submission/`.
2. Load and inspect the dataset.
3. Perform appropriate preprocessing.
4. Encode the target variable.
5. Split the data into training and testing sets using an 80:20 stratified split and random_state=42.
6. Train a Random Forest classification model.
7. Address class imbalance.
8. Evaluate the model using accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC.
9. Save the trained model.
10. Include automated tests.
11. Document important implementation decisions.

## Critical Constraints

- Do not use the `duration` column as a predictive feature.
- Prevent preprocessing leakage.
- Ensure reproducibility.
- Handle unknown categorical values safely.
- Keep the implementation modular and readable.

## Evaluation Restrictions

- Do not inspect or copy the reference implementation in `src/`.
- Do not inspect the reference results in `agent_evaluation/reference_results.md`.
- Develop your own implementation based on the task specification and dataset.

## Expected Output

Create all implementation files inside `agent_submission/`.

At completion, explain:
- What files you created.
- Which model you trained.
- How you handled preprocessing and data leakage.
- Your evaluation results.
- Which automated tests passed.
- Any limitations or assumptions.