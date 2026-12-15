"""Reproduce the selected Week 4 pipeline offline with python -m scripts.export_model."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import prepare_features

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "local" / "Customer Churn.csv"
MODEL = ROOT / "model.joblib"
# SHA-256 of the 570 test labels predicted by the original Week 4 cells, in split order.
REFERENCE_PREDICTIONS = "5cba4a9f179866e3e091bed521c316f4327298c19eabc0886877d885614b5403"


def load_split():
    raw = pd.read_csv(CSV)
    raw.columns = raw.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    clean = raw.drop_duplicates()
    X = prepare_features(clean)
    y = clean["Churn"]
    if len(raw) != 3150 or X.shape != (2850, 13) or X.isna().any().any() or y.isna().any():
        raise ValueError("Check the original UCI CSV and its category codes.")
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_pipeline(X_train):
    numerical = X_train.select_dtypes(include="number").columns.drop("Complains").tolist()
    encoder = OneHotEncoder(drop="if_binary", handle_unknown="ignore")
    preprocessing = ColumnTransformer(
        [
            ("numerical", StandardScaler(), numerical),
            ("binary", "passthrough", ["Complains"]),
            ("categorical", encoder, ["Tariff Plan", "Status"]),
        ],
        sparse_threshold=0,
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]
    )


def main():
    X_train, X_test, y_train, y_test = load_split()
    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1")
    print(f"Train {X_train.shape}, test {X_test.shape}")
    print(f"Test accuracy {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision {precision_score(y_test, predictions):.4f}")
    print(f"Recall {recall_score(y_test, predictions):.4f}")
    print(f"Test F1 {f1_score(y_test, predictions):.4f}")
    print("Confusion matrix", confusion_matrix(y_test, predictions).tolist())
    print(f"CV F1 {folds.round(4)}, mean {folds.mean():.4f}, std {folds.std():.4f}")
    if sha256(predictions.astype("uint8").tobytes()).hexdigest() != REFERENCE_PREDICTIONS:
        raise ValueError("Predictions differ from Week 4. Check the CSV order and library versions.")

    # Replace the working artifact only after the serialized copy passes both checks.
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / MODEL.name
        joblib.dump(pipeline, path, compress=3)
        saved = joblib.load(path)
        np.testing.assert_array_equal(saved.predict(X_test), predictions)
        np.testing.assert_array_equal(saved.predict_proba(X_test), pipeline.predict_proba(X_test))
        path.replace(MODEL)
    print(f"Verified all {len(X_test)} held-out labels and vote shares. Saved {MODEL.name}.")


if __name__ == "__main__":
    main()
