# Reference Model Results

## Dataset
- Name: UCI Bank Marketing
- Total records: 45,211
- Features used: 15
- Target: y
- Training records: 36,168
- Testing records: 9,043
- Split: 80:20
- Random state: 42
- Stratification: Enabled

## 1. Logistic Regression

| Metric | Score |
|---|---:|
| Accuracy | 75% |
| Subscriber Precision | 27% |
| Subscriber Recall | 62% |
| Subscriber F1-score | 37% |
| ROC-AUC | 0.7722 |

## 2. Random Forest

| Metric | Score |
|---|---:|
| Accuracy | 88% |
| Subscriber Precision | 48% |
| Subscriber Recall | 41% |
| Subscriber F1-score | 44% |
| ROC-AUC | 0.7894 |

### Random Forest Confusion Matrix

```text
[[7524  461]
 [ 629  429]]
```

## 3. Threshold Experiment

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.3 | 0.3378 | 0.6257 | 0.4387 |
| 0.4 | 0.4119 | 0.5302 | 0.4636 |
| 0.5 | 0.4771 | 0.4130 | 0.4428 |
| 0.6 | 0.5509 | 0.3119 | 0.3983 |

Best tested threshold by F1-score: **0.4**

## 4. Important Design Decisions

- Removed `duration` to prevent data leakage.
- Used stratified train-test splitting.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used class weighting to address class imbalance.
- Used a Pipeline to prevent preprocessing leakage.
- Saved the trained Random Forest model.

## 5. Automated Tests

Four tests currently pass:

1. Saved model prediction test.
2. Duration removal test.
3. Train-test split test.
4. Target encoding test.

These results serve as the initial reference for evaluating AI-generated implementations.