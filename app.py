"""Streamlit interface for testing the trained PDF classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from extract_features import PDF_HEADER_PATTERN, extract_pdf_features_from_bytes


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "pdf_classifier.keras"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.json"


@st.cache_resource
def load_model_artifacts():
    required_files = (MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS_PATH)
    missing_files = [path.name for path in required_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Missing trained model files in the models folder: "
            + ", ".join(missing_files)
            + ". Train the model first."
        )

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = json.loads(FEATURE_COLUMNS_PATH.read_text(encoding="utf-8"))
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("The saved feature_columns.json is empty or invalid.")
    if scaler.n_features_in_ != len(feature_columns):
        raise ValueError("The saved scaler and feature list have different sizes.")
    return model, scaler, feature_columns


def main() -> None:
    st.set_page_config(page_title="PDF Classifier")
    st.title("PDF Malware Classifier")
    st.write(
        "Upload a PDF to extract static features and get a prediction from the "
        "trained model. The file is analyzed as bytes and is not opened or run."
    )
    st.caption(
        "This is a machine-learning estimate, not a definitive security verdict."
    )

    try:
        model, scaler, feature_columns = load_model_artifacts()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        st.error(f"Could not load the trained model: {error}")
        st.stop()

    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file is None:
        return

    file_bytes = uploaded_file.getvalue()
    if not PDF_HEADER_PATTERN.search(file_bytes[:1024]):
        st.error("The uploaded file does not appear to contain a PDF header.")
        return

    if st.button("Analyze PDF", type="primary"):
        features = extract_pdf_features_from_bytes(file_bytes)
        input_row = {
            column: features.get(column, 0)
            for column in feature_columns
        }
        input_data = pd.DataFrame([input_row], columns=feature_columns)
        if "pdf_version" in input_data.columns:
            input_data["pdf_version"] = pd.to_numeric(
                input_data["pdf_version"], errors="coerce"
            )
        input_data = input_data.apply(pd.to_numeric, errors="coerce")
        input_data = input_data.replace([np.inf, -np.inf], np.nan).fillna(0)

        scaled_data = scaler.transform(input_data)
        malware_probability = float(
            np.asarray(model.predict(scaled_data, verbose=0)).reshape(-1)[0]
        )
        predicted_malware = malware_probability >= 0.5

        st.subheader("Prediction")
        if predicted_malware:
            st.error("Model prediction: Malware")
        else:
            st.success("Model prediction: Benign")
        st.metric("Malware probability", f"{malware_probability:.1%}")
        st.progress(min(max(malware_probability, 0.0), 1.0))

        st.subheader("Extracted PDF features")
        st.dataframe(
            pd.DataFrame(
                [{"feature": name, "value": value} for name, value in features.items()]
            ),
            hide_index=True,
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
