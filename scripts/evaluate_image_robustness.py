#!/usr/bin/env python3
"""Evaluate three saved image heads on a proposed, shared visual protocol.

This script never trains a model and only reads the validation split. Run it with
the repository's Python environment. A --limit run is permanently marked smoke.

From the repository root, with MEMOTION_DATA_DIR set:
    python scripts/evaluate_image_robustness.py --limit 8          # smoke only
    python scripts/evaluate_image_robustness.py --save-features    # all 699 rows

Outputs go to outputs/image_robustness/<timestamp>_<scope>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

DEFAULT_RUNS = {
    42: "mac_seed42_20261103_173602",
    43: "mac_seed43_20261103_173912",
    44: "mac_seed44_20261103_173912",
}
FULL_ROWS = 699
SEEDS = [42, 43, 44]
REPO_ROOT = Path(__file__).resolve().parents[1]
DECLARED_PROTOCOL = "configs/robustness/visual_v1_proposed.json"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    if not rows and fieldnames is None:
        raise ValueError(f"Cannot infer columns for empty {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def donor_indices(sample_ids: list[str], perturbation_seed: int) -> list[int]:
    """A reproducible one-to-one replacement with no self-donors.

    Sort sample IDs by a seeded SHA256 rank and use the next image in that ring.
    Mapping is independent of input row order and shared by all training seeds.
    """
    if len(sample_ids) < 2 or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Replacement requires at least two unique sample IDs")
    order = sorted(sample_ids, key=lambda sid: (
        hashlib.sha256(f"{perturbation_seed}\0replacement\0{sid}".encode()).digest(), sid))
    donors = {sid: order[(i + 1) % len(order)] for i, sid in enumerate(order)}
    index = {sid: i for i, sid in enumerate(sample_ids)}
    return [index[donors[sid]] for sid in sample_ids]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT,
                        help="Repository checkout holding the three heads; default: this checkout")
    parser.add_argument("--data", type=Path, default=None,
                        help="Dataset root with train/ validation/ test/; default: MEMOTION_DATA_DIR")
    parser.add_argument("--out", type=Path,
                        help="Must be a new directory; default: outputs/image_robustness/<timestamp>_<scope>")
    parser.add_argument("--run-map", type=Path,
                        help='JSON mapping seeds to repository run IDs, e.g. {"42":"my_run42",...}')
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--perturbation-seed", type=int, default=2026)
    parser.add_argument("--save-features", action="store_true",
                        help="Save each freshly encoded validation feature set for the multimodal group")
    parser.add_argument("--limit", type=int,
                        help="Smoke check with the first N validation rows; never a formal result")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.limit is not None and not 2 <= args.limit <= FULL_ROWS:
        parser.error("--limit must be between 2 and 699")
    if args.perturbation_seed < 0:
        parser.error("--perturbation-seed must be nonnegative")
    return args


def run(args) -> Path:
    # Imports are deferred so --help works before loading the ML environment.
    import numpy as np
    import pandas as pd
    import torch
    import transformers
    import torchvision
    from PIL import __version__ as pillow_version

    repo = args.repo.expanduser().resolve()
    sys.path.insert(0, str(repo))
    from src.common.data import get_data_dir, load_split, load_image
    from src.image.visual_perturbations import (
        CONDITIONS, PROTOCOL_VERSION, GRAY_RGB,
        prepare_pixels, apply_condition, normalize_pixels,
    )
    data = get_data_dir(str(args.data.expanduser()) if args.data else None).resolve()
    from src.common.metrics import compute_metrics, get_confusion_matrix, predictions_frame
    from src.image.extract_features import load_clip
    from src.image.model import ImageHead
    from src.image.safety import validate_run_id

    runs = dict(DEFAULT_RUNS)
    if args.run_map:
        supplied = json.loads(args.run_map.expanduser().read_text(encoding="utf-8"))
        if not isinstance(supplied, dict):
            raise ValueError("--run-map must contain a JSON object")
        runs = {int(seed): run_id for seed, run_id in supplied.items()}
    if set(runs) != set(SEEDS):
        raise ValueError("Exactly training seeds 42, 43, 44 are required")
    for run_id in runs.values():
        if not isinstance(run_id, str):
            raise ValueError("Every run ID must be a string")
        validate_run_id(run_id)

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Run in the Mac Terminal or explicitly choose --device cpu.")
    torch.set_float32_matmul_precision("highest")

    truth_all = load_split("validation", str(data))
    if len(truth_all) != FULL_ROWS or not truth_all.sample_id.is_unique:
        raise ValueError("Expected all 699 validation rows with unique sample IDs")
    if truth_all.sample_id.isna().any() or not set(truth_all.sarcasm_binary).issubset({0, 1}):
        raise ValueError("Missing sample IDs or invalid binary validation labels")
    truth = truth_all.head(args.limit).copy() if args.limit is not None else truth_all.copy()
    sample_ids = truth.sample_id.astype(str).tolist()
    labels = truth.sarcasm_binary.to_numpy(dtype=np.int64)
    image_paths = [Path(p).resolve() for p in truth.image_abspath]
    validation_root = (data / "validation").resolve()
    for path in image_paths:
        if not path.is_relative_to(validation_root) or not path.is_file():
            raise ValueError(f"Missing or out-of-split validation image: {path}")

    checkpoints, heads, configs, reference_metrics = {}, {}, {}, {}
    canonical_config = None
    for seed in SEEDS:
        checkpoint = repo / "checkpoints/image" / runs[seed] / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Seed {seed} checkpoint not found: {checkpoint}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = saved["config"]
        if config.get("seed") != seed or config.get("threshold") != 0.5:
            raise ValueError(f"Seed {seed}: unexpected saved seed/threshold")
        if config.get("head", {}).get("hidden_dim") != 0:
            raise ValueError(f"Seed {seed}: expected the formal linear head, not an MLP")
        if config.get("feature") != "pooler_output":
            raise ValueError("This protocol expects CLIP 768-dimensional pooler_output")
        comparable_config = {k: v for k, v in config.items() if k != "seed"}
        if canonical_config is None:
            canonical_config = comparable_config
        elif comparable_config != canonical_config:
            raise ValueError("The three checkpoints differ in configuration beyond the training seed")
        head = ImageHead(in_dim=768, hidden_dim=0,
                         dropout=config["head"]["dropout"]).float().eval().to(device)
        head.load_state_dict(saved["state_dict"], strict=True)
        for parameter in head.parameters():
            parameter.requires_grad_(False)
        config_file = repo / "outputs/image" / runs[seed] / "config.json"
        metrics_file = repo / "outputs/image" / runs[seed] / "metrics_validation.json"
        if not config_file.is_file() or not metrics_file.is_file():
            raise FileNotFoundError(f"Seed {seed}: saved run config/metrics missing")
        historical = json.loads(metrics_file.read_text(encoding="utf-8"))
        if historical.get("seed") != seed or historical.get("split") != "validation":
            raise ValueError(f"Seed {seed}: historical metrics have a wrong seed/split")
        checkpoints[seed] = {
            "run_id": runs[seed], "path": str(checkpoint), "sha256": file_sha256(checkpoint),
            "config_path": str(config_file), "config_sha256": file_sha256(config_file),
            "saved_checkpoint_config": config, "best_epoch": saved.get("epoch"),
            "reference_metrics_path": str(metrics_file),
            "reference_metrics_sha256": file_sha256(metrics_file),
        }
        configs[seed], heads[seed], reference_metrics[seed] = config, head, historical

    condition_names = [condition["name"] for condition in CONDITIONS]
    if len(CONDITIONS) != 8 or len(set(condition_names)) != 8 or condition_names[0] != "clean":
        raise ValueError("Expected exactly eight conditions, with clean first")
    protocol = {
        "version": PROTOCOL_VERSION,
        "status": "proposed_unconfirmed",
        "processing_order": ["repository RGB conversion", "official CLIP resize and center crop to 224x224",
                             "visual perturbation in RGB float32 [0,1]", "CLIP mean/std normalization",
                             "frozen CLIP vision encoder", "saved linear head"],
        "implementation_note": "Clean uses the original processor tensor exactly. Perturbations invert its mean/std first; no uint8 requantization or second resize.",
        "conditions": CONDITIONS,
        "perturbation_seed": args.perturbation_seed,
        "gray_rgb": list(GRAY_RGB),
        "gaussian_kernel": "2 * ceil(3 * sigma_pixels) + 1; reflect padding",
        "occlusion": "Seeded sample-ID placement; near-square block with final partial row; round(fraction * H * W) pixels",
        "text_input": "Unchanged; multimodal group must reuse the original sample-ID aligned text",
        "model_training": "No retraining; the same three clean-trained heads evaluate all conditions",
        "replacement": "Diagnostic only: SHA256-ranked ring of validation IDs, no self-donors, no label-based performance metric",
    }
    declared_protocol = repo / DECLARED_PROTOCOL
    if declared_protocol.is_file():
        declared = json.loads(declared_protocol.read_text(encoding="utf-8"))
        for version_key in ["protocol_version", "version"]:
            if version_key in declared and declared[version_key] != PROTOCOL_VERSION:
                raise ValueError("protocol.json version disagrees with the visual module")
        parameter_checks = [
            (declared.get("gaussian_blur", {}).get("sigma_pixels"),
             [c["severity"] for c in CONDITIONS if c["perturbation"] == "gaussian_blur"], "blur strengths"),
            (declared.get("occlusion", {}).get("area_fractions"),
             [c["severity"] for c in CONDITIONS if c["perturbation"] == "occlusion"], "occlusion fractions"),
            (declared.get("occlusion", {}).get("fill_rgb"), list(GRAY_RGB), "occlusion color"),
            (declared.get("missing_image_proxy", {}).get("rgb"), list(GRAY_RGB), "gray placeholder"),
            (declared.get("training_seeds"), SEEDS, "training seeds"),
            (declared.get("input", {}).get("processor"), configs[42]["clip_model_id"], "CLIP model"),
            (declared.get("input", {}).get("revision_requested"), configs[42]["clip_revision"], "CLIP revision"),
        ]
        for stated, actual, parameter in parameter_checks:
            if stated is not None and stated != actual:
                raise ValueError(f"protocol.json {parameter} disagree with the effective configuration")
    now = dt.datetime.now().astimezone()  # this machine's local time zone
    scope = "smoke" if args.limit is not None else "full_validation"
    out = (args.out.expanduser().resolve() if args.out
           else repo / "outputs/image_robustness" / now.strftime(f"%Y%m%d_%H%M%S_%f_{scope}"))
    out.mkdir(parents=True, exist_ok=False)
    for name in ["predictions", "condition_metadata", "replacement"]:
        (out / name).mkdir()
    if args.save_features:
        (out / "features").mkdir()

    sources = [Path(__file__).resolve(), repo / "src/image/visual_perturbations.py",
               repo / "src/image/extract_features.py", repo / "src/image/model.py",
               repo / "src/common/data.py", repo / "src/common/metrics.py"]
    source_hashes = {str(path): file_sha256(path) for path in sources}
    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        repository_status = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True)
    except (OSError, subprocess.CalledProcessError):
        commit, repository_status = None, "Git metadata unavailable"
    source_image_rows = [dict(sample_id=sid, image_path=str(path.relative_to(data)),
                              sha256=file_sha256(path),
                              text_input_sha256=hashlib.sha256(str(text).encode("utf-8")).hexdigest())
                         for sid, path, text in zip(sample_ids, image_paths, truth.text_input)]
    write_csv(out / "source_images.csv", source_image_rows)
    manifest = {
        "completed": False, "smoke": args.limit is not None, "evaluation_scope": scope,
        "expected_full_rows": FULL_ROWS, "n_rows": len(truth), "sample_id_order": sample_ids,
        "seeds": SEEDS, "conditions": CONDITIONS, "protocol_version": PROTOCOL_VERSION,
        "protocol_status": "proposed_unconfirmed", "effective_protocol": protocol,
        "protocol_fingerprint": canonical_hash(protocol),
        "declared_protocol_sha256": file_sha256(declared_protocol) if declared_protocol.is_file() else None,
        "started_local": now.isoformat(), "repository": str(repo), "commit": commit,
        "repository_status": repository_status, "source_sha256": source_hashes,
        "dataset": str(data), "validation_metadata_sha256": file_sha256(data / "validation/metadata.csv"),
        "source_images_manifest_sha256": file_sha256(out / "source_images.csv"),
        "checkpoints": checkpoints, "device": str(device), "precision": "float32; no autocast",
        "batch_size": args.batch_size, "perturbation_seed": args.perturbation_seed,
        "versions": dict(python=sys.version, torch=str(torch.__version__), transformers=transformers.__version__,
                         torchvision=torchvision.__version__, numpy=np.__version__, pandas=pd.__version__, pillow=pillow_version),
        "platform": platform.platform(), "command": [sys.executable, *sys.argv],
        "fresh_clean_features": True, "test_scored": False, "training_performed": False,
        "saved_features": args.save_features, "quality_flags": [],
    }
    write_json(out / "manifest.json", manifest)
    write_json(out / "effective_protocol.json", protocol)
    print(f"Output directory: {out}", flush=True)
    print(f"{scope}: {len(truth)} validation images; device={device}; no training or Test scoring.", flush=True)
    print("Protocol is proposed and still needs team confirmation.", flush=True)
    if scope == "smoke":
        print("SMOKE ONLY: these scores must not enter the formal results table.", flush=True)

    try:
        cfg = configs[42]
        print("Loading the pinned CLIP encoder (first use may download model files)...", flush=True)
        model, processor = load_clip(cfg["clip_model_id"], cfg["clip_revision"], device)
        model.float().eval()
        processor_config = processor.image_processor.to_dict()
        # to_dict should be JSON-safe, but make enum/string representations portable.
        processor_config = json.loads(json.dumps(processor_config, default=str))
        manifest.update(encoder_model_id=cfg["clip_model_id"], encoder_revision_requested=cfg["clip_revision"],
                        encoder_commit_resolved=getattr(model.config, "_commit_hash", None),
                        processor_class=type(processor.image_processor).__name__,
                        processor_config=processor_config,
                        processor_fingerprint=canonical_hash(processor_config))
        write_json(out / "manifest.json", manifest)
        write_json(out / "processor_config.json", processor_config)

        def head_probabilities(head, features):
            pieces = []
            with torch.inference_mode():
                for start in range(0, len(features), args.batch_size):
                    logits = head(features[start:start + args.batch_size].to(device=device, dtype=torch.float32))
                    pieces.append(torch.softmax(logits, dim=1)[:, 1].float().cpu())
            values = torch.cat(pieces).numpy()
            if len(values) != len(truth) or not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
                raise RuntimeError("Invalid head probabilities")
            return values

        metric_rows, clean_metrics, clean_probabilities, clean_features = [], {}, {}, None
        for condition in CONDITIONS:
            name = condition["name"]
            print(f"\nEncoding condition {name}...", flush=True)
            start_time = time.monotonic()
            chunks, metadata = [], []
            with torch.inference_mode():
                for start in range(0, len(truth), args.batch_size):
                    end = min(start + args.batch_size, len(truth))
                    images = [load_image(str(path)) for path in image_paths[start:end]]
                    clean_normalized, rgb01, mean, std = prepare_pixels(processor, images)
                    transformed, records = apply_condition(rgb01, sample_ids[start:end], condition,
                                                            perturbation_seed=args.perturbation_seed)
                    pixel_values = clean_normalized if name == "clean" else normalize_pixels(transformed, mean, std)
                    if pixel_values.shape != (end - start, 3, 224, 224):
                        raise RuntimeError(f"Unexpected CLIP input shape: {tuple(pixel_values.shape)}")
                    features = model.vision_model(pixel_values=pixel_values.to(device=device, dtype=torch.float32)).pooler_output
                    chunks.append(features.float().cpu())
                    for offset, record in enumerate(records):
                        source = source_image_rows[start + offset]
                        metadata.append({**record, "source_image_path": source["image_path"],
                                         "source_image_sha256": source["sha256"],
                                         "original_width": images[offset].width,
                                         "original_height": images[offset].height})
                    print(f"  {end}/{len(truth)}", flush=True)
            features = torch.cat(chunks)
            if tuple(features.shape) != (len(truth), 768) or not torch.isfinite(features).all():
                raise RuntimeError(f"Incomplete or invalid features for {name}")
            if [record["sample_id"] for record in metadata] != sample_ids:
                raise RuntimeError(f"Condition metadata IDs are misaligned for {name}")
            with (out / "condition_metadata" / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
                for record in metadata:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if args.save_features:
                torch.save(dict(sample_id=sample_ids, features=features, labels=torch.tensor(labels),
                                condition=condition, perturbation_seed=args.perturbation_seed,
                                protocol_version=PROTOCOL_VERSION,
                                protocol_fingerprint=manifest["protocol_fingerprint"],
                                processor_fingerprint=manifest["processor_fingerprint"],
                                encoder_commit_resolved=manifest["encoder_commit_resolved"],
                                smoke=manifest["smoke"]), out / "features" / f"{name}.pt")
            if name == "clean":
                clean_features = features
            prediction_dir = out / "predictions" / name
            prediction_dir.mkdir()
            for seed in SEEDS:
                probability = head_probabilities(heads[seed], features)
                prediction = (probability >= 0.5).astype(np.int64)
                metrics = compute_metrics(labels, prediction)
                matrix = get_confusion_matrix(labels, prediction)
                if name == "clean":
                    clean_metrics[seed], clean_probabilities[seed] = metrics, probability.copy()
                frame = predictions_frame(sample_ids, labels, prediction, probability,
                                          configs[seed]["model_name"], "validation", seed)
                frame["perturbation"] = condition["perturbation"]
                frame["severity"] = condition["severity"]
                frame["perturbation_seed"] = args.perturbation_seed
                frame["condition"] = name
                frame["protocol_version"] = PROTOCOL_VERSION
                frame.to_csv(prediction_dir / f"seed{seed}.csv", index=False)
                row = dict(seed=seed, condition=name, perturbation=condition["perturbation"],
                           severity=condition["severity"], perturbation_seed=args.perturbation_seed,
                           protocol_version=PROTOCOL_VERSION, evaluation_scope=scope, n=len(truth), **metrics,
                           tn=int(matrix[0, 0]), fp=int(matrix[0, 1]), fn=int(matrix[1, 0]), tp=int(matrix[1, 1]),
                           drop_macro_f1=clean_metrics[seed]["macro_f1"] - metrics["macro_f1"],
                           drop_f1_0=clean_metrics[seed]["f1_0"] - metrics["f1_0"],
                           drop_recall_0=clean_metrics[seed]["recall_0"] - metrics["recall_0"])
                metric_rows.append(row)
                print(f"  seed {seed}: Macro F1={metrics['macro_f1']:.6f}, class-0 recall={metrics['recall_0']:.6f}", flush=True)
            manifest.setdefault("condition_seconds", {})[name] = round(time.monotonic() - start_time, 3)
            write_json(out / "manifest.json", manifest)
        write_csv(out / "metrics.csv", metric_rows)

        comparison = []
        for seed in SEEDS:
            fresh = clean_metrics[seed]["macro_f1"]
            previous = reference_metrics[seed]["macro_f1"]
            comparable = not manifest["smoke"]
            difference = fresh - previous if comparable else None
            exceeds = comparable and abs(difference) > 0.01
            comparison.append(dict(seed=seed, historical_run=runs[seed], historical_macro_f1=previous,
                                   fresh_clean_macro_f1=fresh, comparable=comparable,
                                   signed_difference=difference, tolerance=0.01, exceeds_tolerance=exceeds))
            if exceeds:
                flag = f"seed{seed}: fresh clean differs from historical Macro F1 by {difference:+.6f}; investigate preprocessing/encoder/device before interpretation"
                manifest["quality_flags"].append(flag)
                print(f"WARNING: {flag}", flush=True)
        write_csv(out / "clean_reference_comparison.csv", comparison)

        # This is a meaning-changing diagnostic, deliberately kept out of metrics.csv.
        # Donor features came from this run's freshly encoded clean images.
        donors = donor_indices(sample_ids, args.perturbation_seed)
        donor_rows = [dict(sample_id=sid, donor_sample_id=sample_ids[j], perturbation_seed=args.perturbation_seed)
                      for sid, j in zip(sample_ids, donors)]
        write_csv(out / "donor_map.csv", donor_rows)
        replacement_summaries = []
        for seed in SEEDS:
            probability = head_probabilities(heads[seed], clean_features[donors])
            original_probability = clean_probabilities[seed]
            original_prediction, replacement_prediction = original_probability >= 0.5, probability >= 0.5
            change = probability.astype(np.float64) - original_probability.astype(np.float64)
            flips = original_prediction != replacement_prediction
            rows = [dict(sample_id=sid, donor_sample_id=sample_ids[donors[i]],
                         clean_predicted_label=int(original_prediction[i]),
                         replacement_predicted_label=int(replacement_prediction[i]),
                         clean_probability_1=float(original_probability[i]), replacement_probability_1=float(probability[i]),
                         flipped=bool(flips[i]), probability_change=float(change[i]),
                         abs_probability_change=float(abs(change[i])), model_name=configs[seed]["model_name"],
                         seed=seed, perturbation_seed=args.perturbation_seed, diagnostic_only=True)
                    for i, sid in enumerate(sample_ids)]
            write_csv(out / "replacement" / f"seed{seed}.csv", rows)
            replacement_summaries.append(dict(seed=seed, n=len(truth), flip_rate=float(np.mean(flips)),
                                             mean_absolute_probability_change=float(np.mean(np.abs(change))),
                                             mean_signed_probability_change=float(np.mean(change)),
                                             perturbation_seed=args.perturbation_seed, diagnostic_only=True))
        write_csv(out / "replacement_diagnostics.csv", replacement_summaries)
        manifest.update(completed=True, finished_local=dt.datetime.now().astimezone().isoformat(),
                        prediction_file_count=len(SEEDS) * len(CONDITIONS),
                        replacement_diagnostic="fresh clean donor features; no accuracy or F1 against original labels",
                        output_sha256={str(path.relative_to(out)): file_sha256(path)
                                       for path in out.rglob("*") if path.is_file() and path.name != "manifest.json"})
        write_json(out / "manifest.json", manifest)
    except BaseException as error:
        manifest["completed"] = False
        manifest["error"] = f"{type(error).__name__}: {error}"
        manifest["stopped_local"] = dt.datetime.now().astimezone().isoformat()
        write_json(out / "manifest.json", manifest)
        raise
    print(f"\nCompleted: {out}", flush=True)
    print("Review clean_reference_comparison.csv and team protocol agreement before interpreting the comparison.", flush=True)
    return out


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
