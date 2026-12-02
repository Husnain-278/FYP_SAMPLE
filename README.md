# PDF Malware Dataset Feature Extractor

This project extracts lightweight static features from PDFs stored in labeled
folders. It reads PDF bytes as data only; it does not open PDFs in a viewer,
execute embedded content, or unpack archives.

Expected layout:

```text
dataset/
├── Bengin/       # labeled benign (0)
└── Malicious/    # labeled malware (1)
```

Run from the project directory:

```bash
python3 extract_features.py
```

The script writes `extracted_data/pdf_features.csv` by default. Override paths
when needed:

```bash
python3 extract_features.py --dataset-dir /path/to/dataset --output features.csv
```

The CSV includes the class label, source file path, PDF version, page/object/
stream counts, and counts of structural or potentially suspicious PDF tokens
such as `/JavaScript`, `/OpenAction`, `/EmbeddedFile`, and `/Launch`. These are
simple static indicators, not a full PDF parser or a malware verdict. Files
without a `.pdf` extension are included when they start with a PDF header; other
files (including archives) are ignored.

Run the focused tests with:

```bash
python3 -m unittest
```

## Train the model

Install the machine-learning dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Extract the features, then train and evaluate the TensorFlow model:

```bash
python extract_features.py
python train_model.py
```

Or run both steps in one command:

```bash
python extract_features.py && python train_model.py
```

The trainer uses a stratified 64% training / 16% validation / 20% test split.
It saves `pdf_classifier.keras`, `scaler.joblib`, and `feature_columns.json`
under `models/`. To use different paths, pass `--dataset-dir` and `--output`
to `extract_features.py`, then pass the CSV path with `--features` to
`train_model.py`.

## Test PDFs in Streamlit

After installing the requirements and training the model, launch the local UI:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, upload a PDF, and choose **Analyze
PDF**. The app displays the model's benign/malware prediction, malware
probability, and extracted static features. It uses the saved model, scaler,
and feature list in `models/`.
