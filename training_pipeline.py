"""
Training and retraining pipeline.

The feature model trains quickly and improves generalization on unknown URLs.
The LSTM retraining path is available for scheduled offline retraining.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from url_features import extract_url_features, get_hostname, get_registered_domain


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "updated_dataset.csv"
FALLBACK_DATASET = PROJECT_ROOT / "dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "malicious_url_lstm_model.h5"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "tokenizer.pkl"
DEFAULT_FEATURE_MODEL_PATH = PROJECT_ROOT / "url_feature_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "data" / "metrics.json"
MAX_LENGTH = 200


def load_training_data(dataset_path: str | Path | None = None) -> pd.DataFrame:
    path = Path(dataset_path) if dataset_path else DEFAULT_DATASET
    if not path.exists():
        path = FALLBACK_DATASET

    data = pd.read_csv(path)
    if "url" not in data.columns:
        raise ValueError("Dataset must contain a 'url' column.")

    if "type" not in data.columns and "label" in data.columns:
        data["type"] = data["label"]

    data["type"] = data["type"].map(
        {
            "benign": 0,
            "legitimate": 0,
            "safe": 0,
            "defacement": 1,
            "malware": 1,
            "malicious": 1,
            "phishing": 1,
            0: 0,
            1: 1,
            "0": 0,
            "1": 1,
        }
    )
    data = data.dropna(subset=["url", "type"])
    data["url"] = data["url"].astype(str)
    data["type"] = data["type"].astype(int)
    data = data.drop_duplicates(subset=["url"])
    return data


def split_by_domain(data: pd.DataFrame):
    groups = data["url"].map(lambda url: get_registered_domain(get_hostname(url)))
    if groups.nunique() >= 10:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(data["url"], data["type"], groups))
        return data.iloc[train_idx], data.iloc[test_idx]
    train, test = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["type"] if data["type"].nunique() == 2 else None,
    )
    return train, test


def feature_matrix(urls: pd.Series) -> np.ndarray:
    rows = [extract_url_features(url) for url in urls.astype(str)]
    return pd.DataFrame(rows).to_numpy(dtype=float)


def train_feature_model(data: pd.DataFrame, output_path: str | Path = DEFAULT_FEATURE_MODEL_PATH):
    train, test = split_by_domain(data)
    x_train = feature_matrix(train["url"])
    y_train = train["type"].to_numpy(dtype=int)
    x_test = feature_matrix(test["url"])
    y_test = test["type"].to_numpy(dtype=int)

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                SGDClassifier(
                    loss="log_loss",
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                    tol=1e-4,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "classification_report": classification_report(y_test, predictions, zero_division=0),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }
    joblib.dump(model, output_path)
    return metrics


def train_lstm_model(
    data: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH,
    epochs: int = 5,
    batch_size: int = 128,
):
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    train, test = split_by_domain(data)
    tokenizer = Tokenizer(char_level=True, lower=True, oov_token="<OOV>")
    tokenizer.fit_on_texts(train["url"].astype(str))

    x_train = pad_sequences(
        tokenizer.texts_to_sequences(train["url"].astype(str)),
        maxlen=MAX_LENGTH,
    )
    x_test = pad_sequences(
        tokenizer.texts_to_sequences(test["url"].astype(str)),
        maxlen=MAX_LENGTH,
    )
    y_train = train["type"].to_numpy(dtype=int)
    y_test = test["type"].to_numpy(dtype=int)

    model = Sequential(
        [
            Embedding(len(tokenizer.word_index) + 1, 64, input_length=MAX_LENGTH),
            LSTM(64),
            Dropout(0.35),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
    )

    probabilities = model.predict(x_test, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "classification_report": classification_report(y_test, predictions, zero_division=0),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }

    model.save(model_path)
    with Path(tokenizer_path).open("wb") as handle:
        pickle.dump(tokenizer, handle)
    return metrics


def retrain(
    dataset_path: str | Path | None = None,
    train_lstm: bool = False,
    epochs: int = 5,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> dict[str, object]:
    data = load_training_data(dataset_path)
    metrics: dict[str, object] = {
        "dataset_rows": int(len(data)),
        "class_counts": data["type"].value_counts().to_dict(),
    }
    metrics["feature_model"] = train_feature_model(data)
    if train_lstm:
        metrics["lstm_model"] = train_lstm_model(data, epochs=epochs)

    output = Path(metrics_path)
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--train-lstm", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    metrics = retrain(args.dataset, train_lstm=args.train_lstm, epochs=args.epochs)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
