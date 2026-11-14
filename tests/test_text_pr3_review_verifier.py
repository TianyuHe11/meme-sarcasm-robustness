"""Artifact-verifier acceptance tests; these do not train or run a model.

Run from the repository root:
    python -m unittest discover -s tests -p test_text_pr3_review_verifier.py

Local Validation metadata and the fixed PR Git object are required. No data or
models are downloaded. All deliberately damaged CSVs are temporary copies.
"""

import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/verify_text_pr3_review.py"
REPRODUCTION = ROOT / "Team_Review/text/pr3_review_20261113/reproduction"
PR_COMMIT = "3a49aa86b21df06dbfb69a9418806a55d242e044"


def git_blob(path):
    result = subprocess.run(
        ["git", "show", f"{PR_COMMIT}:{path}"],
        cwd=ROOT, capture_output=True, check=False,
    )
    if result.returncode:
        raise unittest.SkipTest(f"Fixed PR object is unavailable: {path}")
    return result.stdout


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def write_csv_copy(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ReviewVerifierAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        metadata_path = ROOT / "data/MMSoc_Memotion_exported/validation/metadata.csv"
        needed = [SCRIPT, metadata_path, REPRODUCTION / "predictions_validation.csv",
                  REPRODUCTION / "config.json", REPRODUCTION / "metrics_validation.json"]
        missing = [str(path.relative_to(ROOT)) for path in needed if not path.is_file()]
        if missing:
            raise unittest.SkipTest("Local acceptance fixtures unavailable: " + ", ".join(missing))

        spec = importlib.util.spec_from_file_location("text_pr3_review_verifier", SCRIPT)
        cls.verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.verifier)
        metadata_rows = csv_rows(metadata_path.read_bytes())
        cls.metadata = {row["sample_id"]: row for row in metadata_rows}
        cls.prediction_bytes = (REPRODUCTION / "predictions_validation.csv").read_bytes()
        cls.config = json.loads((REPRODUCTION / "config.json").read_text())
        cls.metrics = json.loads((REPRODUCTION / "metrics_validation.json").read_text())
        cls.perturbation_source = git_blob("src/text/perturbations.py")
        cls.corrupted_csv = git_blob("Team_Review/text/robustness/corrupted_validation_text.csv")
        cls.protocol = json.loads(git_blob("Team_Review/text/robustness/perturbation_protocol.json"))

    def test_original_artifacts_pass(self):
        """The unmodified controls must pass before corruption rejection is useful."""
        self.verifier.check_run(
            "fixture", self.prediction_bytes, self.config, self.metrics, self.metadata,
        )
        self.verifier.check_perturbations(
            self.perturbation_source, self.corrupted_csv, self.protocol, self.metadata,
        )

    def assert_prediction_copy_rejected(self, mutate):
        rows = csv_rows(self.prediction_bytes)
        mutate(rows)
        with tempfile.TemporaryDirectory(prefix="text-pr3-negative-") as temp:
            damaged = Path(temp) / "predictions_validation.csv"
            write_csv_copy(damaged, rows)
            with self.assertRaises(ValueError):
                self.verifier.check_run(
                    "fixture", damaged.read_bytes(), self.config, self.metrics, self.metadata,
                )

    def test_duplicate_id_rejected(self):
        """Keep 699 rows but duplicate one ID; row count alone is insufficient."""
        def duplicate(rows):
            rows[-1]["sample_id"] = rows[0]["sample_id"]
        self.assert_prediction_copy_rejected(duplicate)

    def test_true_label_mismatch_rejected(self):
        """A saved truth label cannot disagree with the same sample's metadata."""
        def flip_truth(rows):
            rows[0]["true_label"] = str(1 - int(rows[0]["true_label"]))
        self.assert_prediction_copy_rejected(flip_truth)

    def test_nan_probability_rejected(self):
        """NaN must not slip through probability-range or threshold checks."""
        def set_nan(rows):
            rows[0]["probability_1"] = "nan"
        self.assert_prediction_copy_rejected(set_nan)

    def test_modified_perturbed_text_rejected(self):
        """A single changed derived string must fail exact regeneration."""
        rows = csv_rows(self.corrupted_csv)
        rows[0]["perturbed_text"] += " accidental-extra-character"
        with tempfile.TemporaryDirectory(prefix="text-pr3-text-negative-") as temp:
            damaged = Path(temp) / "corrupted_validation_text.csv"
            write_csv_copy(damaged, rows)
            with self.assertRaises(ValueError):
                self.verifier.check_perturbations(
                    self.perturbation_source, damaged.read_bytes(), self.protocol, self.metadata,
                )

    def test_existing_output_preserved(self):
        """The command must refuse to replace an existing evidence record."""
        with tempfile.TemporaryDirectory(prefix="text-pr3-output-negative-") as temp:
            output = Path(temp) / "evidence.json"
            sentinel = b"existing-evidence-must-survive\n"
            output.write_bytes(sentinel)
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--output", str(output)],
                cwd=ROOT, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_bytes(), sentinel)
            self.assertRegex(result.stderr.lower(), r"exist|overwrit")

    def test_missing_data_directory_does_not_create_output(self):
        """Missing local data is an error, not a reason to create PASS evidence."""
        with tempfile.TemporaryDirectory(prefix="text-pr3-missing-data-") as temp:
            output = Path(temp) / "evidence.json"
            missing_data = Path(temp) / "dataset-not-present"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--data-dir", str(missing_data),
                 "--output", str(output)],
                cwd=ROOT, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            self.assertFalse(missing_data.exists())
            self.assertIn("metadata.csv", result.stderr)

    def test_missing_fixed_git_object_fails_without_download_command(self):
        """A missing local commit must fail before data access or a fetch call."""
        unavailable = subprocess.CompletedProcess(
            args=["git", "rev-parse"], returncode=128, stdout=b"",
            stderr=b"fatal: required commit is unavailable",
        )
        with mock.patch.object(self.verifier.subprocess, "run", return_value=unavailable) as run:
            with self.assertRaisesRegex(ValueError, "no download attempted"):
                self.verifier.verify(ROOT / "data/MMSoc_Memotion_exported", REPRODUCTION.parent)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["git", "rev-parse", f"{PR_COMMIT}^{{commit}}"])


if __name__ == "__main__":
    unittest.main()
