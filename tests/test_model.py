import joblib
from src.preprocessing import prepare_data


def test_saved_model_predictions():

    model = joblib.load("models/random_forest_model.pkl")

    X_train, X_test, y_train, y_test, _ = prepare_data(
        "data/raw/bank-full.csv"
    )

    predictions = model.predict(X_test)

    # Check prediction count
    assert len(predictions) == len(y_test)

    # Check that predictions contain only valid classes
    assert set(predictions).issubset({0, 1})

    print("Model prediction test passed!")
    