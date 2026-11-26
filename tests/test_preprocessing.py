from src.preprocessing import prepare_data


def test_duration_is_removed():

    X_train, X_test, y_train, y_test, _ = prepare_data(
        "data/raw/bank-full.csv"
    )

    assert "duration" not in X_train.columns
    assert "duration" not in X_test.columns


def test_train_test_split():

    X_train, X_test, y_train, y_test, _ = prepare_data(
        "data/raw/bank-full.csv"
    )

    assert len(X_train) == 36168
    assert len(X_test) == 9043

    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_target_encoding():

    X_train, X_test, y_train, y_test, _ = prepare_data(
        "data/raw/bank-full.csv"
    )

    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})
