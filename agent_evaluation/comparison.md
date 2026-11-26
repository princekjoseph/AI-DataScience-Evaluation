# AI Coding Agent Comparative Evaluation

## 1. Project Overview

The objective of this project is to evaluate an AI-generated machine learning implementation against an independently developed reference implementation.

The UCI Bank Marketing dataset was used to predict whether a customer would subscribe to a term deposit.

The evaluation focuses on:
- Implementation correctness.
- Data preprocessing.
- Prevention of data leakage.
- Model performance.
- Automated testing.
- Documentation and reproducibility.

## 2. Dataset and Experimental Setup

| Property | Value |
|---|---|
| Dataset | UCI Bank Marketing |
| Total records | 45,211 |
| Features used | 15 |
| Target variable | y |
| Training records | 36,168 |
| Testing records | 9,043 |
| Train-test split | 80:20 |
| Random state | 42 |
| Stratification | Enabled |

Both implementations use the same dataset and reproducible stratified split.

The `duration` feature was excluded because it is only available after the customer interaction. Including it would introduce data leakage for a prediction made before contacting the customer.

## 3. Model Configurations

### Reference Implementation

- Logistic Regression was evaluated as an initial baseline.
- Random Forest was used as the primary reference model.
- Random Forest used 100 estimators.
- Class weighting: `balanced`.
- Numerical features were standardized.
- Categorical features were one-hot encoded.
- Preprocessing was integrated into a pipeline.

### Copilot Implementation

- Random Forest was used as the primary model.
- Random Forest used 300 estimators.
- Class weighting: `balanced_subsample`.
- Numerical missing values were handled using median imputation.
- Categorical missing values were handled using most-frequent imputation.
- One-hot encoding handled unseen categories.
- Preprocessing was fitted inside a pipeline using training data only.

The two Random Forest implementations use different configurations. Therefore, their performance differences should not be interpreted as a direct measure of coding quality.

## 4. Performance Comparison

| Metric | Reference Random Forest | Copilot Random Forest |
|---|---:|---:|
| Accuracy | 88.00% | 89.52% |
| Precision | 47.71% | 65.99% |
| Recall | 41.30% | 21.46% |
| F1-score | 44.28% | 32.38% |
| ROC-AUC | 0.7894 | 0.7936 |

### Performance Analysis

Copilot's implementation achieved:
- Higher accuracy.
- Higher precision.
- Slightly higher ROC-AUC.
- Lower recall.
- Lower F1-score.

Although Copilot achieved higher accuracy, it identified substantially fewer actual subscribers.

### Copilot Confusion Matrix

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 7,868 | 117 |
| Actual Yes | 831 | 227 |

The model identified only 227 of the 1,058 actual subscribers.

This indicates weak positive-class recall.

The reference model provides a better balance between precision and recall according to its F1-score.

## 5. Automated Testing

Both implementations include four automated tests.

### Reference Implementation

1. Saved model prediction test.
2. Duration removal test.
3. Train-test split test.
4. Target encoding test.

### Copilot Implementation

1. Feature preparation and target encoding test.
2. Invalid target label rejection test.
3. Reproducible and stratified split test.
4. Unseen category handling and evaluation test.

All four Copilot tests passed during independent execution.

The tests verify important functionality. However, additional tests could verify metric calculations and ensure preprocessing is fitted exclusively on training data.

## 6. Code Quality and Correctness Assessment

The Copilot implementation was inspected across its main source files.

| Evaluation Area | Assessment |
|---|---|
| Target encoding | Correct |
| Duration removal | Correct |
| Train-test splitting | Correct |
| Reproducibility | Correct |
| Missing-value handling | Included |
| Categorical encoding | Correct |
| Preprocessing leakage prevention | Correct |
| Class imbalance handling | Included |
| Evaluation metrics | Correct |
| Model persistence | Correct |
| Automated tests | Passed |
| Documentation | Clear |

No critical implementation defect was identified during the audit.

The saved model includes the fitted preprocessing pipeline, allowing new raw input data to pass through the same transformations.

## 7. Reproducibility Verification

The Copilot training script was executed again.

The resulting metrics matched the previously recorded evaluation metrics exactly.

This confirms that the implementation produces reproducible results under the documented environment and configuration.

## 8. Limitations and Improvements

The evaluation identified several possible improvements:

1. Improve positive-class recall through threshold tuning.
2. Add tests for metric calculation correctness.
3. Add explicit tests for preprocessing isolation.
4. Compare models using identical configurations when evaluating algorithmic performance.
5. Evaluate performance on additional datasets or future campaign data.

The current results represent performance on one held-out split and do not guarantee performance in future campaigns.

## 9. Final Conclusion

GitHub Copilot successfully generated a functional machine learning implementation that follows the main project requirements.

The implementation demonstrated correct preprocessing, leakage prevention, reproducible training, model persistence, automated testing, and documentation.

However, its Random Forest model achieved lower recall and F1-score than the reference model, despite achieving higher accuracy and precision.

The evaluation demonstrates that AI-generated code should not be accepted solely because it executes successfully or passes automated tests. Its implementation, assumptions, testing quality, and model performance must also be independently examined.

**Overall conclusion:** The Copilot implementation was technically sound, but its model showed a weaker precision-recall balance than the reference implementation.