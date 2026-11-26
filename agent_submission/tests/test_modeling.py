import numpy as np
import pandas as pd
import pytest

from agent_submission.modeling import (
    evaluate_model,
    prepare_features_and_target,
    split_dataset,
    train_model,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": list(range(20, 50)),
            "job": ["admin"] * 15 + ["technician"] * 15,
            "duration": list(range(30)),
            "y": ["no"] * 20 + ["yes"] * 10,
        }
    )


def test_preparation_drops_duration_and_encodes_target(sample_data: pd.DataFrame) -> None:
    features, target = prepare_features_and_target(sample_data)

    assert "duration" not in features.columns
    assert set(target.unique()) == {0, 1}
    assert target.tolist() == [0] * 20 + [1] * 10


def test_unrecognized_target_label_is_rejected(sample_data: pd.DataFrame) -> None:
    sample_data.loc[0, "y"] = "maybe"

    with pytest.raises(ValueError, match="unsupported labels"):
        prepare_features_and_target(sample_data)


def test_split_is_reproducible_and_stratified(sample_data: pd.DataFrame) -> None:
    features, target = prepare_features_and_target(sample_data)

    first = split_dataset(features, target)
    second = split_dataset(features, target)

    assert first[0].equals(second[0])
    assert first[1].equals(second[1])
    assert first[2].value_counts(normalize=True).sort_index().to_numpy() == pytest.approx(
        target.value_counts(normalize=True).sort_index().to_numpy()
    )
    assert len(first[1]) == 6


def test_pipeline_handles_unseen_category_and_evaluates(sample_data: pd.DataFrame) -> None:
    features, target = prepare_features_and_target(sample_data)
    model, _, X_test, _, y_test = train_model(features, target)

    future = X_test.iloc[[0]].copy()
    future["job"] = "new-job-category"
    prediction = model.predict(future)
    metrics = evaluate_model(model, X_test, y_test)

    assert prediction.shape == (1,)
    assert np.isin(prediction, [0, 1]).all()
    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "confusion_matrix",
    }
    assert np.asarray(metrics["confusion_matrix"]).shape == (2, 2)
