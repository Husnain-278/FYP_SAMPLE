"""Extract lightweight static features from labeled PDF folders."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterator


CLASS_LABELS = {
    "benign": (0, "Benign"),
    "bengin": (0, "Benign"),
    "malicious": (1, "Malware"),
    "malware": (1, "Malware"),
}

FEATURE_COLUMNS = (
    "file_size",
    "pdf_version",
    "page_count",
    "object_count",
    "stream_count",
    "xref_stream_count",
    "javascript_count",
    "js_count",
    "open_action_count",
    "additional_action_count",
    "embedded_file_count",
    "launch_count",
    "acroform_count",
    "xfa_count",
    "encrypt_count",
    "metadata_count",
    "uri_count",
    "object_stream_count",
)

TOKEN_PATTERNS = {
    "page_count": re.compile(rb"/Type\s*/Page\b", re.IGNORECASE),
    "object_count": re.compile(rb"\b\d+\s+\d+\s+obj\b", re.IGNORECASE),
    "stream_count": re.compile(rb"\bstream\b", re.IGNORECASE),
    "xref_stream_count": re.compile(rb"/Type\s*/XRef\b", re.IGNORECASE),
    "javascript_count": re.compile(rb"/JavaScript\b", re.IGNORECASE),
    "js_count": re.compile(rb"/JS\b", re.IGNORECASE),
    "open_action_count": re.compile(rb"/OpenAction\b", re.IGNORECASE),
    "additional_action_count": re.compile(rb"/AA\b", re.IGNORECASE),
    "embedded_file_count": re.compile(rb"/EmbeddedFile\b", re.IGNORECASE),
    "launch_count": re.compile(rb"/Launch\b", re.IGNORECASE),
    "acroform_count": re.compile(rb"/AcroForm\b", re.IGNORECASE),
    "xfa_count": re.compile(rb"/XFA\b", re.IGNORECASE),
    "encrypt_count": re.compile(rb"/Encrypt\b", re.IGNORECASE),
    "metadata_count": re.compile(rb"/Metadata\b", re.IGNORECASE),
    "uri_count": re.compile(rb"/URI\b", re.IGNORECASE),
    "object_stream_count": re.compile(rb"/ObjStm\b", re.IGNORECASE),
}
PDF_HEADER_PATTERN = re.compile(rb"%PDF-")
PDF_VERSION_PATTERN = re.compile(rb"%PDF-(\d\.\d)", re.IGNORECASE)


def extract_pdf_features(pdf_path: Path) -> dict[str, int | str]:
    """Return file metadata and simple structural token counts for one PDF."""
    return extract_pdf_features_from_bytes(pdf_path.read_bytes())


def extract_pdf_features_from_bytes(data: bytes) -> dict[str, int | str]:
    """Return file metadata and simple structural token counts from PDF bytes."""
    version_match = PDF_VERSION_PATTERN.search(data[:1024])
    features: dict[str, int | str] = {
        "file_size": len(data),
        "pdf_version": (
            version_match.group(1).decode("ascii") if version_match else ""
        ),
    }
    features.update(
        {
            name: len(pattern.findall(data))
            for name, pattern in TOKEN_PATTERNS.items()
        }
    )
    return features


def iter_labeled_pdfs(dataset_dir: Path) -> Iterator[tuple[Path, int, str]]:
    """Yield PDFs under recognized class directories in stable order."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    for class_dir in sorted(dataset_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        class_info = CLASS_LABELS.get(class_dir.name.casefold())
        if class_info is None:
            continue
        label, label_name = class_info
        for pdf_path in sorted(class_dir.rglob("*")):
            if pdf_path.is_file() and _is_pdf_file(pdf_path):
                yield pdf_path, label, label_name


def _is_pdf_file(path: Path) -> bool:
    if path.suffix.casefold() == ".pdf":
        return True
    with path.open("rb") as input_file:
        return PDF_HEADER_PATTERN.match(input_file.read(1024)) is not None


def extract_dataset(dataset_dir: Path) -> list[dict[str, int | str]]:
    """Extract features and labels for every PDF in the dataset directory."""
    rows = []
    for pdf_path, label, label_name in iter_labeled_pdfs(dataset_dir):
        rows.append(
            {
                "label": label,
                "label_name": label_name,
                "file_name": pdf_path.name,
                "relative_path": pdf_path.relative_to(dataset_dir).as_posix(),
                **extract_pdf_features(pdf_path),
            }
        )
    if not rows:
        raise ValueError(f"No PDFs found in labeled folders under {dataset_dir}")
    return rows


def write_csv(rows: list[dict[str, int | str]], output_path: Path) -> None:
    """Write extracted rows to CSV, creating the output directory if needed."""
    fieldnames = ["label", "label_name", "file_name", "relative_path", *FEATURE_COLUMNS]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Extract static features from PDFs in labeled dataset folders."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=project_dir / "dataset",
        help="Folder containing Benign/Bengin and Malicious class folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "extracted_data" / "pdf_features.csv",
        help="CSV file to write (default: extracted_data/pdf_features.csv).",
    )
    args = parser.parse_args()

    rows = extract_dataset(args.dataset_dir)
    write_csv(rows, args.output)
    benign_count = sum(row["label"] == 0 for row in rows)
    malware_count = len(rows) - benign_count
    print(f"Extracted {len(rows)} PDFs: {benign_count} benign, {malware_count} malware")
    print(f"CSV written to {args.output}")


if __name__ == "__main__":
    main()
