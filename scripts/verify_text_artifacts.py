"""Validate the delivered text results without loading or training a model.

Run from any directory:
    /usr/local/bin/python3 scripts/verify_text_artifacts.py

Optional --output writes a JSON evidence record, refusing to overwrite a file.
Only Python's standard library is required.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROWS = {"train": 5593, "validation": 699, "test": 700}
LABELS = {"not_sarcastic": 0, "general": 1, "twisted_meaning": 1, "very_twisted": 1}
GROUPS = {(0, 0): "correct_class_0", (0, 1): "incorrect_class_0",
          (1, 1): "correct_class_1", (1, 0): "incorrect_class_1"}


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def close(a, b):
    return math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(
        float(a), float(b), rel_tol=0, abs_tol=1e-12
    )


def divide(a, b):
    return a / b if b else 0.0


def validate(data_dir, review_dir, config_path):
    problems, inputs, datasets, dataset_summary = [], {}, {}, {}

    def check(condition, message):
        if not condition:
            problems.append(message)

    def remember(name, path):
        inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    for split, count in EXPECTED_ROWS.items():
        path = remember(f"dataset/{split}/metadata.csv", data_dir / split / "metadata.csv")
        rows = read_csv(path, ["sample_id", "text_input", "sarcasm_binary", "sarcasm", "split"])
        ids = [r["sample_id"] for r in rows]
        check(len(rows) == count, f"{split}: expected {count} rows, got {len(rows)}")
        check(all(ids) and len(set(ids)) == len(ids), f"{split}: empty or duplicate sample_id")
        check(all(r["sarcasm_binary"] in {"0", "1"} for r in rows), f"{split}: invalid binary label")
        check(all(str(LABELS.get(r["sarcasm"], "invalid")) == r["sarcasm_binary"] for r in rows),
              f"{split}: sarcasm-to-binary mapping mismatch")
        check(all(r["split"] == split for r in rows), f"{split}: wrong split field")
        datasets[split] = {r["sample_id"]: r for r in rows}
        dataset_summary[split] = {"rows": len(rows), "class_counts": dict(Counter(
            r["sarcasm_binary"] for r in rows)),
            "blank_text_rows": sum(not r["text_input"].strip() for r in rows)}

    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        check(not (datasets[left].keys() & datasets[right].keys()), f"ID overlap: {left}/{right}")

    config = json.loads(remember("configs/text_baseline.json", config_path).read_text())
    saved_config = json.loads(remember("review/config.json", review_dir / "config.json").read_text())
    metrics = json.loads(remember("review/metrics_validation.json", review_dir / "metrics_validation.json").read_text())
    check(config == saved_config, "source config differs from saved review config")
    threshold = float(saved_config["threshold"])
    check(math.isfinite(threshold) and 0 <= threshold <= 1, "invalid threshold")
    check(metrics["seed"] == saved_config["seed"], "metrics/config seed mismatch")
    check(metrics["model_name"] == saved_config["model_name"], "metrics/config model_name mismatch")
    check(metrics["split"] == "validation", "metrics split is not validation")
    check(close(metrics["threshold"], threshold), "metrics/config threshold mismatch")

    predictions = read_csv(remember("review/predictions_validation.csv", review_dir / "predictions_validation.csv"),
                           ["sample_id", "true_label", "predicted_label", "probability_1", "model_name", "split", "seed"])
    pred_by_id = {r["sample_id"]: r for r in predictions}
    check(len(predictions) == EXPECTED_ROWS["validation"], "prediction row count is not 699")
    check(len(pred_by_id) == len(predictions), "duplicate prediction sample_id")
    check(pred_by_id.keys() == datasets["validation"].keys(), "prediction IDs differ from validation metadata")
    matrix = [[0, 0], [0, 0]]
    for row in predictions:
        sid = row["sample_id"]
        truth, predicted, probability = int(row["true_label"]), int(row["predicted_label"]), float(row["probability_1"])
        if truth not in (0, 1) or predicted not in (0, 1):
            raise ValueError(f"{sid}: labels must be 0/1")
        check(math.isfinite(probability) and 0 <= probability <= 1, f"{sid}: invalid probability")
        check(predicted == int(probability >= threshold), f"{sid}: probability/threshold label mismatch")
        check(row["model_name"] == saved_config["model_name"] and row["split"] == "validation"
              and int(row["seed"]) == saved_config["seed"], f"{sid}: model/split/seed mismatch")
        if sid in datasets["validation"]:
            check(truth == int(datasets["validation"][sid]["sarcasm_binary"]), f"{sid}: true_label differs from metadata")
        matrix[truth][predicted] += 1

    computed = {"accuracy": divide(matrix[0][0] + matrix[1][1], len(predictions))}
    for label in (0, 1):
        tp, fp, fn = matrix[label][label], matrix[1-label][label], matrix[label][1-label]
        computed[f"precision_{label}"] = divide(tp, tp + fp)
        computed[f"recall_{label}"] = divide(tp, tp + fn)
        computed[f"f1_{label}"] = divide(2 * tp, 2 * tp + fp + fn)
    computed["macro_f1"] = (computed["f1_0"] + computed["f1_1"]) / 2
    for name, value in computed.items():
        check(close(value, metrics[name]), f"recorded {name} differs from recomputed value")

    reviews = read_csv(remember("review/manual_review.csv", review_dir / "manual_review.csv"),
                       ["sample_id", "text_input", "true_label", "predicted_label", "probability_1", "correct", "review_category", "review_notes"])
    check(len(reviews) == 32 and len({r["sample_id"] for r in reviews}) == 32,
          "manual review must contain 32 unique samples")
    check(Counter(r["review_category"] for r in reviews) == Counter({name: 8 for name in GROUPS.values()}),
          "manual review must contain 8 samples per category")
    for row in reviews:
        sid = row["sample_id"]
        if sid not in pred_by_id or sid not in datasets["validation"]:
            problems.append(f"review {sid}: missing source prediction or metadata")
            continue
        original = pred_by_id[sid]
        check(all(row[k] == original[k] for k in ("true_label", "predicted_label")), f"review {sid}: labels differ from predictions")
        check(close(row["probability_1"], original["probability_1"]), f"review {sid}: probability differs from prediction")
        text = datasets["validation"][sid]["text_input"] or "[NO_TEXT]"
        check(row["text_input"] == text, f"review {sid}: text differs from metadata")
        pair = (int(row["true_label"]), int(row["predicted_label"]))
        check(row["review_category"] == GROUPS.get(pair), f"review {sid}: wrong review_category")
        check(row["correct"] == str(pair[0] == pair[1]), f"review {sid}: wrong correct field")
        check(bool(row["review_notes"].strip()), f"review {sid}: empty notes")

    log = read_csv(remember("review/training_log.csv", review_dir / "training_log.csv"),
                   ["epoch", "training_loss", "validation_loss", "validation_macro_f1", "validation_accuracy"])
    check([int(r["epoch"]) for r in log] == list(range(1, int(saved_config["epochs"]) + 1)),
          "training log epochs differ from config")
    check(all(math.isfinite(float(r[k])) for r in log for k in
              ("training_loss", "validation_loss", "validation_macro_f1", "validation_accuracy")),
          "nonfinite value in training log")
    best = max(log, key=lambda r: float(r["validation_macro_f1"]))
    for log_name, metric_name in [("validation_macro_f1", "macro_f1"), ("validation_accuracy", "accuracy"),
                                  ("validation_loss", "validation_loss")]:
        check(close(best[log_name], metrics[metric_name]), f"best logged epoch {log_name} differs from recorded metrics")

    remember("checker/scripts/verify_text_artifacts.py", Path(__file__))
    remember("review/confusion_matrix_validation.png", review_dir / "confusion_matrix_validation.png")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    return {
        "status": "PASS" if not problems else "FAIL", "problems": problems,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "python_version": platform.python_version(), "platform": platform.platform(),
        "scope": "Artifact consistency against metadata; no training, checkpoint inference, or human semantic review.",
        "numeric_absolute_tolerance": 1e-12,
        "datasets": dataset_summary, "prediction_rows": len(predictions),
        "confusion_matrix_true_rows_predicted_columns": matrix, "recomputed_metrics": computed,
        "manual_review_rows": len(reviews), "manual_review_category_counts": dict(Counter(r["review_category"] for r in reviews)),
        "best_logged_epoch": int(best["epoch"]),
        "limitations": ["Text equality is checked only for the 32 review rows; the other prediction rows contain no text.",
                        "Loss and training duration cannot be recomputed from prediction CSVs; loss is compared only with the log.",
                        "Input hashes identify this dataset snapshot; no teammate-supplied hashes were available for comparison.",
                        "Test metadata is checked for integrity only; no Test predictions or scores are computed.",
                        "Review-note presence is checked, not the correctness of its interpretation."],
        "input_sha256": inputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/MMSoc_Memotion_exported")
    parser.add_argument("--review-dir", type=Path, default=ROOT / "Team_Review/text")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/text_baseline.json")
    parser.add_argument("--output", type=Path, help="New JSON report path; an existing file is never overwritten")
    args = parser.parse_args()
    try:
        report = validate(args.data_dir, args.review_dir, args.config)
        if args.output:
            with args.output.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["status"] == "PASS" else 1
    except (OSError, ValueError, KeyError, IndexError, csv.Error) as error:
        print(f"TEXT ARTIFACT CHECK FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
