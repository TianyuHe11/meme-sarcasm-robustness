"""Recheck the PR #3 review evidence using only Python's standard library.

No training, model inference, downloads, checkout changes, or Test scoring.
Run from any directory; --output creates a new JSON file and never overwrites.
The pinned, repository-owned perturbation module is executed in memory.
"""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PR_COMMIT = "3a49aa86b21df06dbfb69a9418806a55d242e044"
MODEL_REVISION = "1c4513b2eedbda136f57676a34eea67aba266e5c"
DEFAULT_BUNDLE = ROOT / "Team_Review/text/pr3_review_20261113"
PRED_COLUMNS = ["sample_id", "true_label", "predicted_label", "probability_1",
                "model_name", "split", "seed"]
METRIC_TOLERANCE = 5.00001e-7  # Some saved metrics are rounded to six decimals.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_csv(data, required, label):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    require(len(fields) == len(set(fields)), f"{label}: duplicate CSV columns")
    require(set(required) <= set(fields), f"{label}: missing required columns")
    rows = list(reader)
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows),
            f"{label}: malformed CSV row")
    return rows


def finite(value, label):
    number = float(value)
    require(math.isfinite(number), f"{label}: nonfinite number")
    return number


def near(left, right, label, tolerance=METRIC_TOLERANCE):
    require(abs(finite(left, label) - finite(right, label)) <= tolerance,
            f"{label}: saved and recomputed values differ")


def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def check_run(run_name, prediction_bytes, config, saved_metrics, metadata):
    rows = parse_csv(prediction_bytes, PRED_COLUMNS, run_name)
    ids = [r["sample_id"] for r in rows]
    require(len(rows) == 699, f"{run_name}: expected 699 predictions")
    require(len(set(ids)) == len(ids), f"{run_name}: duplicate sample_id")
    require(ids == list(metadata), f"{run_name}: IDs/order differ from Validation metadata")
    require(config["model_id"] == "distilbert/distilbert-base-uncased"
            and config["revision"] == MODEL_REVISION, f"{run_name}: unexpected model/revision")
    require(config["seed"] == 42 and config["freeze_encoder"] is False,
            f"{run_name}: expected fine-tuned seed 42")
    require(config["threshold"] == 0.5, f"{run_name}: expected threshold 0.5")
    for key in ("seed", "model_name", "threshold"):
        require(saved_metrics[key] == config[key], f"{run_name}: metrics/config {key} mismatch")
    require(saved_metrics["split"] == "validation", f"{run_name}: wrong metric split")
    matrix = [[0, 0], [0, 0]]
    by_id = {}
    for r in rows:
        sid = r["sample_id"]
        require(r["true_label"] in ("0", "1") and r["predicted_label"] in ("0", "1"),
                f"{run_name}/{sid}: labels must be 0/1")
        truth, pred = int(r["true_label"]), int(r["predicted_label"])
        require(truth == int(metadata[sid]["sarcasm_binary"]),
                f"{run_name}/{sid}: true_label differs from metadata")
        probability = finite(r["probability_1"], f"{run_name}/{sid}")
        require(0 <= probability <= 1, f"{run_name}/{sid}: probability outside [0,1]")
        require(pred == int(probability >= config["threshold"]),
                f"{run_name}/{sid}: probability/threshold mismatch")
        require(r["model_name"] == config["model_name"] and r["split"] == "validation"
                and r["seed"] == "42", f"{run_name}/{sid}: wrong model/split/seed")
        matrix[truth][pred] += 1
        by_id[sid] = {"truth": truth, "prediction": pred, "probability": probability}
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    metrics = {"accuracy": (tn + tp) / len(rows)}
    for c in (0, 1):
        hit, false_positive, false_negative = matrix[c][c], matrix[1-c][c], matrix[c][1-c]
        metrics[f"precision_{c}"] = divide(hit, hit + false_positive)
        metrics[f"recall_{c}"] = divide(hit, hit + false_negative)
        metrics[f"f1_{c}"] = divide(2 * hit, 2 * hit + false_positive + false_negative)
    metrics["macro_f1"] = (metrics["f1_0"] + metrics["f1_1"]) / 2
    for key, value in metrics.items():
        near(value, saved_metrics[key], f"{run_name}/{key}")
    summary = {"rows": len(rows), "actual_label_counts": {"0": tn+fp, "1": fn+tp},
               "predicted_label_counts": {"0": tn+fn, "1": fp+tp},
               "positive_label": 1, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
               "confusion_matrix_true_rows_predicted_columns": matrix,
               "correct": tn+tp, "incorrect": fp+fn, "recomputed_metrics": metrics}
    return summary, by_id


def compare_predictions(reference, candidate):
    require(reference.keys() == candidate.keys(), "comparison: sample IDs differ")
    changes = Counter()
    probability_differences = []
    for sid, original in reference.items():
        new = candidate[sid]
        require(original["truth"] == new["truth"], "comparison: true labels differ")
        if original["prediction"] != new["prediction"]:
            changes[f"true_{original['truth']}_from_{original['prediction']}_to_{new['prediction']}"] += 1
        probability_differences.append(abs(original["probability"] - new["probability"]))
    different = sum(changes.values())
    return {"same_labels": len(reference)-different, "different_labels": different,
            "transitions": dict(sorted(changes.items())),
            "mean_absolute_probability_difference": sum(probability_differences)/len(reference),
            "max_absolute_probability_difference": max(probability_differences)}


def check_perturbations(source_bytes, csv_bytes, protocol, metadata):
    require(protocol["perturbation_seed"] == 2026, "unexpected perturbation seed")
    operations = ["char_delete", "char_substitute", "word_delete"]
    rates = [0.05, 0.1, 0.2]
    require(protocol["rates"] == rates and protocol["perturbations"] == operations,
            "unexpected perturbation conditions")
    namespace = {"__name__": "pinned_pr3_perturbations"}
    exec(compile(source_bytes, f"{PR_COMMIT}:src/text/perturbations.py", "exec"), namespace)
    perturb = namespace["perturb_text"]
    rows = parse_csv(csv_bytes, ["sample_id", "true_label", "original_text", "perturbed_text",
                                "perturbation", "rate", "perturb_seed"], "corrupted Validation")
    require(len(rows) == 6291, "expected 6291 corrupted Validation rows")
    seen, baseline, groups = set(), {}, defaultdict(list)
    unchanged = Counter()
    for r in rows:
        sid, operation = r["sample_id"], r["perturbation"]
        rate = finite(r["rate"], "perturbation rate")
        key = (sid, operation, rate)
        require(sid in metadata and operation in operations and rate in rates,
                f"perturbations: unexpected sample or condition {key}")
        require(key not in seen, f"perturbations: duplicate {key}")
        seen.add(key)
        require(r["perturb_seed"] == "2026", f"perturbations/{sid}: wrong seed")
        require(r["true_label"] == metadata[sid]["sarcasm_binary"]
                and r["original_text"] == metadata[sid]["text_input"],
                f"perturbations/{sid}: original text/label differs from metadata")
        generated = perturb(r["original_text"], sid, operation, rate, 2026)
        require(generated == r["perturbed_text"], f"perturbations: regenerated text differs for {key}")
        baseline[key] = generated
        groups[(operation, rate)].append(sid)
        unchanged[(operation, rate)] += r["original_text"] == r["perturbed_text"]
    expected_conditions = {(op, rate) for op in operations for rate in rates}
    require(set(groups) == expected_conditions, "perturbations: missing conditions")
    require(all(ids == list(metadata) for ids in groups.values()),
            "perturbations: IDs/order differ from Validation metadata")
    state = random.getstate()
    try:
        shuffled = rows.copy()
        random.Random(917).shuffle(shuffled)
        for index, r in enumerate(shuffled):
            random.seed(index + 781)
            for _ in range(13):
                random.random()
            key = (r["sample_id"], r["perturbation"], float(r["rate"]))
            require(perturb(r["original_text"], *key, 2026) == baseline[key],
                    f"perturbations: order/global RNG dependence for {key}")
    finally:
        random.setstate(state)
    # Observation of the existing behavior, not an assertion that it is desirable.
    empty_examples = [
        {"input": value, "outputs_at_rate_0.1": {
            op: perturb(value, "x", op, 0.1, 2026) for op in operations}}
        for value in (None, "", "   ", "[NO_TEXT]")
    ]
    return {"rows": len(rows), "conditions": 9, "rows_per_condition": 699,
            "seed": 2026, "regenerated_text_mismatches": 0,
            "reordered_and_global_rng_disturbed_mismatches": 0,
            "original_text_labels_and_order_match_metadata": True,
            "unchanged_by_condition": [
                {"perturbation": op, "rate": rate, "unchanged": unchanged[(op, rate)], "total": 699}
                for op in operations for rate in rates],
            "empty_input_examples_sample_id_x": empty_examples}


def git_bytes(*arguments):
    # Partial clones must also fail locally rather than fetching missing blobs.
    git_environment = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    result = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True,
                            env=git_environment)
    if result.returncode:
        raise ValueError("Cannot read the required local Git object; no download attempted: "
                         + " ".join(arguments) + ". " + result.stderr.decode(errors="replace").strip())
    return result.stdout


def verify(data_dir, bundle_dir):
    hashes = {}

    def read_file(path):
        data = path.read_bytes()
        try:
            label = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            label = "external/validation/metadata.csv" if path.name == "metadata.csv" else str(path)
        hashes[label] = hashlib.sha256(data).hexdigest()
        return data

    def read_json(path):
        def reject_constant(value):
            raise ValueError(f"{path.name}: invalid JSON numeric constant {value}")
        return json.loads(read_file(path), parse_constant=reject_constant)

    def source(path):
        data = git_bytes("show", f"{PR_COMMIT}:{path}")
        hashes[f"git:{PR_COMMIT}:{path}"] = hashlib.sha256(data).hexdigest()
        return data

    require(git_bytes("rev-parse", f"{PR_COMMIT}^{{commit}}").decode().strip() == PR_COMMIT,
            "pinned PR commit is unavailable")
    metadata_rows = parse_csv(read_file(data_dir / "validation/metadata.csv"),
                              ["sample_id", "sarcasm_binary", "text_input", "split"], "metadata")
    require(len(metadata_rows) == 699, "metadata: expected 699 Validation rows")
    metadata = {r["sample_id"]: r for r in metadata_rows}
    require(len(metadata) == 699 and all(metadata), "metadata: blank or duplicate ID")
    require(all(r["split"] == "validation" and r["sarcasm_binary"] in ("0", "1")
                for r in metadata_rows), "metadata: invalid split or label")
    require(Counter(r["sarcasm_binary"] for r in metadata_rows) == {"0": 161, "1": 538},
            "metadata: unexpected actual label counts")
    base = ROOT / "Team_Review/text"
    directories = {
        "teammate_reference": base,
        "local_old_original_environment": base / "reproduction_20261021",
        "local_old_same_environment_repeat": base / "repeat_same_environment_20261021",
        "local_old_locked_environment": base / "locked_environment_20261021",
        "local_refactored_locked_environment": bundle_dir / "reproduction",
    }
    runs, predictions = {}, {}
    for name, directory in directories.items():
        config = read_json(directory / "config.json")
        metrics = read_json(directory / "metrics_validation.json")
        prediction_bytes = read_file(directory / "predictions_validation.csv")
        runs[name], predictions[name] = check_run(name, prediction_bytes, config, metrics, metadata)
        log = parse_csv(read_file(directory / "training_log.csv"),
                        ["epoch", "training_loss", "validation_loss", "validation_macro_f1", "validation_accuracy"], name)
        require([r["epoch"] for r in log] == [str(i) for i in range(1, config["epochs"]+1)],
                f"{name}: logged epochs do not match config")
        for r in log:
            for field in ("training_loss", "validation_loss", "validation_macro_f1", "validation_accuracy"):
                finite(r[field], f"{name}/{field}")
        best = max(log, key=lambda r: float(r["validation_macro_f1"]))
        near(best["validation_macro_f1"], metrics["macro_f1"], f"{name}/best epoch F1")
        near(best["validation_accuracy"], metrics["accuracy"], f"{name}/best epoch accuracy")
        near(best["validation_loss"], metrics["validation_loss"], f"{name}/best epoch loss")
        runs[name]["best_logged_epoch"] = int(best["epoch"])
        if name == "teammate_reference":
            for file in ("predictions_validation.csv", "metrics_validation.json", "config.json"):
                require((directory / file).read_bytes() == source(f"Team_Review/text/{file}"),
                        f"local reference {file} differs from the pinned PR")
    reference = predictions["teammate_reference"]
    comparisons = {}
    for name, pred in predictions.items():
        if name == "teammate_reference":
            continue
        comparisons[name] = compare_predictions(reference, pred)
        delta = runs[name]["recomputed_metrics"]["macro_f1"] - runs["teammate_reference"]["recomputed_metrics"]["macro_f1"]
        comparisons[name].update(macro_f1_delta=delta, within_D11_macro_f1_tolerance=abs(delta) <= 0.01)
    comparisons["old_first_vs_repeat"] = compare_predictions(
        predictions["local_old_original_environment"], predictions["local_old_same_environment_repeat"])
    comparisons["old_first_vs_locked"] = compare_predictions(
        predictions["local_old_original_environment"], predictions["local_old_locked_environment"])
    protocol = json.loads(source("Team_Review/text/robustness/perturbation_protocol.json"))
    perturbations = check_perturbations(source("src/text/perturbations.py"),
        source("Team_Review/text/robustness/corrupted_validation_text.csv"), protocol, metadata)
    field_evidence = {}
    required_conditions = {"perturbation", "severity", "perturbation_seed"}
    for model in ("finetuned_reference", "frozen_seed42"):
        path = f"Team_Review/text/robustness/{model}_error_analysis.csv"
        fields = next(csv.reader(io.StringIO(source(path).decode("utf-8-sig"))))
        field_evidence[model] = {"observed_columns": fields,
            "missing_identifiers": sorted({"model_name", "split", "seed", "perturbation_seed"} - set(fields)),
            "rate_is_present_but_named_severity_in_team_rules": "rate" in fields}
    helper = ast.parse(source("src/common/metrics.py"))
    helper_columns = next(ast.literal_eval(node.value) for node in helper.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PRED_COLUMNS" for t in node.targets))
    require(helper_columns == PRED_COLUMNS, "shared helper schema changed")
    # Hash the inspected caller too. This is source evidence, not executed inference.
    source("src/text/evaluate_robustness.py")
    field_evidence["shared_prediction_helper"] = {"columns_from_source_ast": helper_columns,
        "missing_condition_fields": sorted(required_conditions - set(helper_columns)),
        "scope": "Helper schema extracted from code; per-condition exported prediction files were not read or regenerated."}
    info = read_json(bundle_dir / "reproduction/training_info.json")
    near(info["best_validation_macro_f1"], runs["local_refactored_locked_environment"]["recomputed_metrics"]["macro_f1"],
         "training info/best Macro-F1")
    require(info["best_epoch"] == runs["local_refactored_locked_environment"]["best_logged_epoch"],
            "training info/best epoch differs")
    execution_log = read_file(bundle_dir / "reproduction/repro.log").decode()
    steps, current = {}, None
    for line in execution_log.splitlines():
        match = re.match(r"^=== (env|verify|train|evaluate|verify_preds) ", line)
        if match:
            current = match.group(1)
        match = re.match(r"^=== exit (\d+) ", line)
        if match and current:
            require(current not in steps, "execution log: duplicate step")
            steps[current] = int(match.group(1))
            current = None
    require(steps == {"env": 0, "verify": 1, "train": 0, "evaluate": 0, "verify_preds": 0},
            "execution log: unexpected historical step statuses")
    require("Using device: mps" in execution_log and "PREDICTIONS OK" in execution_log,
            "execution log: expected MPS/prediction check evidence missing")
    read_file(bundle_dir / "reproduction/confusion_matrix_validation.png")
    read_file(Path(__file__))
    return {
        "status": "PASS", "scope": "Saved prediction consistency and deterministic text generation only; review findings remain open.",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "reviewed_pr_commit": PR_COMMIT,
        "checker_checkout_commit": git_bytes("rev-parse", "HEAD").decode().strip(),
        "checker_python_version": platform.python_version(), "checker_platform": platform.platform(),
        "saved_metric_absolute_tolerance": METRIC_TOLERANCE, "runs": runs,
        "comparisons": comparisons, "perturbations": perturbations,
        "review_field_evidence": field_evidence,
        "historical_execution": {"source": "preserved 2026-11-12 repro.log, not a new training run",
                                 "step_exit_codes": steps, "all_historical_steps_passed": False,
                                 "checkpoint_in_bundle": False},
        "limitations": [
            "No training or model inference is performed by this checker; no Test data is read or scored.",
            "The new-run checkpoint was not preserved in this evidence bundle; its inference cannot be replayed from the bundle.",
            "The historical run did not capture its code commit or full package freeze in the execution log; source attribution also relies on the preserved review/worktree records.",
            "All four local retrainings used seed 42; they are not independent training seeds.",
            "Loss is compared with the training log, not recomputed from logits; PNG content is hashed, not visually verified.",
            "The pinned perturbation module is repository code executed in memory; this is not an independent implementation of the perturbation algorithm.",
            "Exact regeneration is checked on this Python version, not guaranteed across other versions.",
            "The full robustness model predictions, aggregates and figures from the earlier agent audit are not reverified here.",
            "PASS means these evidence checks succeeded; it does not close the three PR comments or approve the PR."],
        "input_sha256": dict(sorted(hashes.items())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/MMSoc_Memotion_exported")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, help="Create a new JSON report; existing files are refused")
    args = parser.parse_args(argv)
    try:
        if args.output and args.output.exists():
            raise ValueError(f"Output already exists; refusing to overwrite: {args.output}")
        report = verify(args.data_dir, args.bundle_dir)
        rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(rendered)
        print(rendered, end="")
        return 0
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration, SyntaxError, csv.Error) as error:
        print(f"PR3 REVIEW CHECK FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
