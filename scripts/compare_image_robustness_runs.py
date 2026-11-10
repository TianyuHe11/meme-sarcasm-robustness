#!/usr/bin/env python3
"""Compare a new image robustness run with a reference run, prediction by prediction.

Uses saved validation predictions only; nothing is trained, tuned or scored on Test.
Intended for the second-member reproduction: run the evaluator on your machine, then

    python scripts/compare_image_robustness_runs.py \
        Team_Review/image/robustness_20261103/run outputs/image_robustness/<your run>

Exit code 0 only when every seed/condition pair meets both checks; 1 otherwise.
  1. Absolute Macro-F1 difference <= 0.01 (the team tolerance, decision D11).
  2. At most 7 of the 699 predicted labels differ (about 1%).
The second check exists because this model is close to chance: flipping more than a
hundred predictions can leave Macro-F1 within 0.01, so the metric alone cannot show
that two runs agree. Different hardware (MPS, CUDA, CPU) shifts features slightly and
may flip a few predictions that sit at the 0.5 threshold; the largest probability
difference is printed so that case can be told apart from a real mismatch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = [42, 43, 44]
CONDITIONS = ["clean", "blur_sigma1", "blur_sigma2", "blur_sigma4",
              "occlusion_10", "occlusion_25", "occlusion_40", "gray"]


def macro_f1(truth: np.ndarray, prediction: np.ndarray) -> float:
    total = 0.0
    for label in (0, 1):
        tp = int(((prediction == label) & (truth == label)).sum())
        fp = int(((prediction == label) & (truth != label)).sum())
        fn = int(((prediction != label) & (truth == label)).sum())
        total += 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return total / 2


def read(run: Path, condition: str, seed: int) -> pd.DataFrame:
    path = run / "predictions" / condition / f"seed{seed}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    frame = pd.read_csv(path, float_precision="round_trip", dtype={"sample_id": str})
    for column in ("sample_id", "true_label", "predicted_label", "probability_1"):
        if column not in frame.columns:
            raise ValueError(f"{path}: missing column {column}")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.01, help="Allowed absolute Macro-F1 difference")
    parser.add_argument("--max-label-disagreements", type=int, default=7,
                        help="Allowed differing predicted labels per seed/condition pair")
    args = parser.parse_args()
    if not 0 <= args.tolerance < 1:
        parser.error("--tolerance must be within [0, 1)")
    if args.max_label_disagreements < 0:
        parser.error("--max-label-disagreements must not be negative")
    rows, failed = [], False
    for condition in CONDITIONS:
        for seed in SEEDS:
            a, b = read(args.reference, condition, seed), read(args.candidate, condition, seed)
            if len(a) != len(b) or a.sample_id.tolist() != b.sample_id.tolist():
                raise ValueError(f"{condition} seed {seed}: the two runs cover different samples or orders "
                                 f"({len(a)} vs {len(b)} rows); a --limit smoke run cannot be compared")
            if not np.array_equal(a.true_label.to_numpy(), b.true_label.to_numpy()):
                raise ValueError(f"{condition} seed {seed}: true labels differ between the runs")
            truth = a.true_label.to_numpy()
            fa, fb = macro_f1(truth, a.predicted_label.to_numpy()), macro_f1(truth, b.predicted_label.to_numpy())
            difference = abs(fa - fb)
            disagreements = int((a.predicted_label != b.predicted_label).sum())
            problems = []
            if difference > args.tolerance:
                problems.append("MACRO-F1 OUTSIDE TOLERANCE")
            if disagreements > args.max_label_disagreements:
                problems.append("TOO MANY LABEL DISAGREEMENTS")
            failed |= bool(problems)
            rows.append(dict(condition=condition, seed=seed, reference_macro_f1=fa, candidate_macro_f1=fb,
                             abs_difference=difference, label_disagreements=disagreements,
                             max_abs_probability_difference=float(
                                 np.abs(a.probability_1.to_numpy() - b.probability_1.to_numpy()).max()),
                             status="; ".join(problems) or "ok"))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"\n{len(table)} seed/condition pairs, {len(a)} samples each; "
          f"largest Macro-F1 difference {table.abs_difference.max():.6f} (tolerance {args.tolerance:g}); "
          f"{int(table.label_disagreements.sum())} label disagreements in total; "
          f"largest probability difference {table.max_abs_probability_difference.max():.3g}.")
    print("COMPARISON FAILED: at least one pair fails a check (see the status column)." if failed else "COMPARISON OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
