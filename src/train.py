import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from preprocessing import prepare_data


# Load and prepare data
X_train, X_test, y_train, y_test, preprocessor = prepare_data(
    "data/raw/bank-full.csv"
)

# Create model pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate the model
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC SCORE")
print(roc_auc_score(y_test, y_prob))

print("\nTHRESHOLD EXPERIMENT")

for threshold in [0.3, 0.4, 0.5, 0.6]:

    custom_pred = (y_prob >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print("Precision:", precision_score(y_test, custom_pred))
    print("Recall:", recall_score(y_test, custom_pred))
    print("F1-score:", f1_score(y_test, custom_pred))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("\nModel saved successfully!")