import csv
import tempfile
import unittest
from pathlib import Path

from extract_features import (
    extract_dataset,
    extract_pdf_features,
    extract_pdf_features_from_bytes,
    write_csv,
)


class ExtractFeaturesTests(unittest.TestCase):
    def test_extracts_pdf_tokens_and_version(self):
        sample = (
            b"%PDF-1.7\n"
            b"1 0 obj << /Type /Page /OpenAction /JavaScript /JS >> endobj\n"
            b"2 0 obj << /Type /Pages >> stream data endstream\n"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "sample.pdf"
            pdf_path.write_bytes(sample)

            features = extract_pdf_features(pdf_path)

        self.assertEqual(features, extract_pdf_features_from_bytes(sample))
        self.assertEqual(features["pdf_version"], "1.7")
        self.assertEqual(features["page_count"], 1)
        self.assertEqual(features["object_count"], 2)
        self.assertEqual(features["stream_count"], 1)
        self.assertEqual(features["open_action_count"], 1)
        self.assertEqual(features["javascript_count"], 1)
        self.assertEqual(features["js_count"], 1)

    def test_extracts_labeled_pdfs_and_ignores_non_pdf_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            benign_dir = dataset_dir / "Bengin"
            malware_dir = dataset_dir / "Malicious"
            benign_dir.mkdir()
            malware_dir.mkdir()
            (benign_dir / "good.pdf").write_bytes(b"%PDF-1.4\n/Type /Page")
            (malware_dir / "bad.PDF").write_bytes(b"%PDF-1.5\n/OpenAction")
            (malware_dir / "extensionless-sample").write_bytes(
                b"%PDF-1.6\n/JavaScript"
            )
            (malware_dir / "unusual-header").write_bytes(b"%PDF-unknown\n/URI")
            (malware_dir / "archive.7z").write_bytes(b"archive data %PDF-1.7")

            rows = extract_dataset(dataset_dir)

        self.assertEqual([row["label"] for row in rows], [0, 1, 1, 1])
        self.assertEqual(
            [row["label_name"] for row in rows],
            ["Benign", "Malware", "Malware", "Malware"],
        )
        self.assertEqual(rows[1]["relative_path"], "Malicious/bad.PDF")
        self.assertEqual(rows[2]["relative_path"], "Malicious/extensionless-sample")
        self.assertEqual(rows[3]["relative_path"], "Malicious/unusual-header")

    def test_writes_rows_to_csv(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory) / "dataset"
            benign_dir = dataset_dir / "Benign"
            benign_dir.mkdir(parents=True)
            (benign_dir / "good.pdf").write_bytes(b"%PDF-1.4\n")
            output_path = Path(temporary_directory) / "out" / "features.csv"

            write_csv(extract_dataset(dataset_dir), output_path)
            with output_path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "0")
        self.assertEqual(rows[0]["file_name"], "good.pdf")


if __name__ == "__main__":
    unittest.main()
