import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_data(file_path):

    df = pd.read_csv(file_path, sep=";")

    X = df.drop(columns=["y", "duration"])
    y = df["y"].map({"no": 0, "yes": 1})

    categorical = [
        col for col in X.columns
        if pd.api.types.is_string_dtype(X[col])
    ]

    numerical = [
        col for col in X.columns
        if col not in categorical
    ]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":

    result = prepare_data("data/raw/bank-full.csv")

    X_train, X_test, y_train, y_test, preprocessor = result

    print("Preprocessing successful!")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features:", X_train.shape[1])