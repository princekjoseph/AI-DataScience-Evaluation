"""Training and evaluation helpers for the bank marketing classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "y"
POSITIVE_LABEL = "yes"
RANDOM_STATE = 42


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the semicolon-delimited bank marketing dataset."""
    data = pd.read_csv(path, sep=";")
    if TARGET not in data.columns:
        raise ValueError(f"Dataset must contain target column {TARGET!r}.")
    return data


def prepare_features_and_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Remove post-contact duration and encode subscription as 0/1."""
    if TARGET not in data.columns:
        raise ValueError(f"Dataset must contain target column {TARGET!r}.")

    labels = data[TARGET].map({"no": 0, "yes": 1})
    if labels.isna().any():
        invalid = sorted(data.loc[labels.isna(), TARGET].astype(str).unique())
        raise ValueError(f"Target contains unsupported labels: {invalid}")

    features = data.drop(columns=[TARGET, "duration"], errors="ignore")
    return features, labels.astype("int64")


def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create the required reproducible 80:20 stratified train/test split."""
    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    """Build a leakage-safe preprocessing and Random Forest pipeline."""
    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[("preprocessor", preprocessing), ("classifier", classifier)]
    )


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[Pipeline, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split the data and fit the pipeline on the training partition only."""
    X_train, X_test, y_train, y_test = split_dataset(features, target)
    model = build_pipeline(X_train)
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def evaluate_model(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, Any]:
    """Calculate classification metrics with the positive class set to 1."""
    predictions = model.predict(features)
    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(features)[:, positive_index]
    matrix = confusion_matrix(target, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1_score": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "confusion_matrix": matrix.tolist(),
    }
