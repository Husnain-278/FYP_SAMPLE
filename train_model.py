"""Train and evaluate the PDF classifier from extracted feature data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


NON_FEATURE_COLUMNS = {"label", "label_name", "file_name", "relative_path"}


def load_features(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load labels and numeric model features from the extractor CSV."""
    import numpy as np
    import pandas as pd

    data = pd.read_csv(csv_path)
    if "label" not in data.columns:
        raise ValueError(f"CSV has no 'label' column: {csv_path}")

    labels = pd.to_numeric(data.pop("label"), errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Labels must be numeric 0 (benign) or 1 (malware).")
    if labels.nunique() != 2:
        raise ValueError("Training requires both benign (0) and malware (1) samples.")

    features = data.drop(
        columns=[column for column in NON_FEATURE_COLUMNS if column in data.columns]
    )
    if features.empty:
        raise ValueError("CSV contains no feature columns.")

    if "pdf_version" in features.columns:
        features["pdf_version"] = pd.to_numeric(
            features["pdf_version"], errors="coerce"
        )
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0)
    return features, labels.astype("int64")


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train and evaluate a TensorFlow PDF malware classifier."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=project_dir / "extracted_data" / "pdf_features.csv",
        help="Feature CSV produced by extract_features.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "models",
        help="Directory for the trained model, scaler, and feature list.",
    )
    args = parser.parse_args()

    if not args.features.is_file():
        parser.error(
            f"Feature CSV not found: {args.features}. "
            "Run 'python3 extract_features.py' first."
        )

    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    tf.keras.utils.set_random_seed(42)
    X, y = load_features(args.features)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    model = Sequential(
        [
            tf.keras.Input(shape=(X_train_scaled.shape[1],)),
            Dense(256, activation="relu"),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation="relu"),
            BatchNormalization(),
            Dropout(0.2),
            Dense(64, activation="relu"),
            BatchNormalization(),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    early_stop = EarlyStopping(
        monitor="val_loss",
        min_delta=0.0001,
        patience=15,
        mode="min",
        restore_best_weights=True,
        verbose=1,
    )
    model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=300,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1,
    )

    _, train_accuracy = model.evaluate(X_train_scaled, y_train, verbose=0)
    _, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    predictions = (model.predict(X_test_scaled, verbose=0).ravel() > 0.5).astype(int)

    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1 score: {f1_score(y_test, predictions, zero_division=0):.4f}")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Benign", "Malware"],
            zero_division=0,
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.output_dir / "pdf_classifier.keras")
    import joblib

    joblib.dump(scaler, args.output_dir / "scaler.joblib")
    (args.output_dir / "feature_columns.json").write_text(
        json.dumps(list(X.columns), indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Model and preprocessing files saved in {args.output_dir}")


if __name__ == "__main__":
    main()
