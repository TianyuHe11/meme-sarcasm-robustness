#!/usr/bin/env python3
"""Sampling uncertainty and threshold-free diagnostics for an image robustness run.

Uses saved validation predictions only. It does not train, load a model, re-tune a
threshold or score Test. The formal metric remains Macro-F1 at the fixed 0.5
threshold; everything here is supplementary and exists to keep small differences
from being over-read.

From the repository root:
    python scripts/analyze_image_robustness_uncertainty.py \
        Team_Review/image/robustness_20261103/run --out outputs/image_robustness/uncertainty_check

What it adds to scripts/summarize_image_robustness.py
  1. Paired bootstrap over the 699 validation samples. The three training seeds
     share one validation set and one frozen feature cache, so their standard
     deviation does not describe sampling uncertainty.
  2. AUROC of probability_1, which does not depend on the 0.5 threshold.
  3. How many samples each condition predicts as class 0, and Macro-F1 when a
     condition is forced to predict as many class-0 samples as its own clean run
     (a label-free diagnostic, never a reported score).
  4. A label-permutation reference: Macro-F1 of the same predictions against
     shuffled labels, i.e. chance level at that prediction rate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEEDS = [42, 43, 44]
N_ROWS = 699
CONDITIONS = ["clean", "blur_sigma1", "blur_sigma2", "blur_sigma4",
              "occlusion_10", "occlusion_25", "occlusion_40", "gray"]
REQUIRED = ["sample_id", "true_label", "predicted_label", "probability_1", "seed",
            "condition", "perturbation", "severity"]


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def macro_f1(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Macro-F1 along the last axis; a class with no TP, FP or FN scores 0.

    Same definition as src.common.metrics.compute_metrics (zero_division=0).
    """
    total = np.zeros(truth.shape[:-1], dtype=np.float64)
    for label in (0, 1):
        tp = ((prediction == label) & (truth == label)).sum(-1)
        fp = ((prediction == label) & (truth != label)).sum(-1)
        fn = ((prediction != label) & (truth == label)).sum(-1)
        denominator = 2 * tp + fp + fn
        total += np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)
    return total / 2


def auroc(truth: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Rank-based AUROC along the last axis (ties share the average rank).

    NaN where a row has one class only or a constant probability.
    """
    ranks = rankdata(probability, axis=-1)
    positive = truth == 1
    n1 = positive.sum(-1).astype(np.float64)
    n0 = truth.shape[-1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        value = ((ranks * positive).sum(-1) - n1 * (n1 + 1) / 2) / (n0 * n1)
    constant = probability.max(-1) == probability.min(-1)
    return np.where((n0 == 0) | (n1 == 0) | constant, np.nan, value)


def rate_matched_prediction(probability: np.ndarray, n_class0: int) -> np.ndarray | None:
    """Predict class 0 for the n_class0 lowest probabilities; None if ties make it arbitrary."""
    if not 0 < n_class0 < len(probability):
        return None
    order = np.argsort(probability, kind="stable")
    if probability[order[n_class0 - 1]] == probability[order[n_class0]]:
        return None
    prediction = np.ones(len(probability), dtype=np.int64)
    prediction[order[:n_class0]] = 0
    return prediction


def load_predictions(results: Path):
    labels, ids, frames, hashes, meta = None, None, {}, {}, {}
    for condition in CONDITIONS:
        for seed in SEEDS:
            path = results / "predictions" / condition / f"seed{seed}.csv"
            frame = pd.read_csv(path, float_precision="round_trip", dtype={"sample_id": str})
            missing = [c for c in REQUIRED if c not in frame.columns]
            if missing:
                raise ValueError(f"{path}: missing columns {missing}")
            if len(frame) != N_ROWS or not frame.sample_id.is_unique:
                raise ValueError(f"{path}: expected {N_ROWS} unique validation samples")
            if set(frame.seed) != {seed} or set(frame.condition) != {condition}:
                raise ValueError(f"{path}: seed or condition column disagrees with its location")
            probability = frame.probability_1.to_numpy(dtype=np.float64)
            if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                raise ValueError(f"{path}: probabilities must be finite and within [0, 1]")
            if not np.array_equal((probability >= 0.5).astype(int), frame.predicted_label.to_numpy()):
                raise ValueError(f"{path}: predicted_label is not probability_1 >= 0.5")
            truth = frame.true_label.to_numpy(dtype=np.int64)
            if not set(truth.tolist()) <= {0, 1}:
                raise ValueError(f"{path}: labels must be 0/1")
            if labels is None:
                labels, ids = truth, frame.sample_id.tolist()
            elif not np.array_equal(labels, truth) or ids != frame.sample_id.tolist():
                raise ValueError(f"{path}: sample order or labels differ between files")
            frames[(condition, seed)] = probability
            hashes[str(path.relative_to(results))] = sha256(path)
            meta[condition] = (str(frame.perturbation.iloc[0]), float(frame.severity.iloc[0]))
    return labels, frames, hashes, meta


def interval(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def analyse(labels, frames, meta, n_bootstrap, n_permutation, seed):
    rng = np.random.default_rng(seed)
    resample = rng.integers(0, N_ROWS, size=(n_bootstrap, N_ROWS))
    shuffled = np.stack([rng.permutation(labels) for _ in range(n_permutation)])
    boot_labels = labels[resample]
    per_seed, boot_f1, boot_auc = [], {}, {}
    clean_n0 = {s: int((frames[("clean", s)] < 0.5).sum()) for s in SEEDS}
    for condition in CONDITIONS:
        for s in SEEDS:
            probability = frames[(condition, s)]
            prediction = (probability >= 0.5).astype(np.int64)
            observed = float(macro_f1(labels, prediction))
            null = macro_f1(shuffled, np.broadcast_to(prediction, shuffled.shape))
            matched = rate_matched_prediction(probability, clean_n0[s])
            per_seed.append(dict(
                seed=s, condition=condition, perturbation=meta[condition][0], severity=meta[condition][1],
                n=N_ROWS, macro_f1=observed, auroc=float(auroc(labels, probability)),
                n_predicted_0=int((prediction == 0).sum()),
                mean_probability_1=float(probability.mean()),
                constant_prediction=bool(probability.max() == probability.min()),
                chance_macro_f1_mean=float(null.mean()), chance_macro_f1_p95=float(np.percentile(null, 95)),
                permutation_p_value=float((1 + (null >= observed).sum()) / (1 + n_permutation)),
                macro_f1_at_clean_prediction_rate=(float(macro_f1(labels, matched))
                                                   if matched is not None else float("nan"))))
            boot_f1[(condition, s)] = macro_f1(boot_labels, prediction[resample])
            boot_auc[(condition, s)] = auroc(boot_labels, probability[resample])
    per_seed = pd.DataFrame(per_seed)
    clean = per_seed[per_seed.condition == "clean"].set_index("seed")
    per_seed["drop_macro_f1"] = [float(clean.loc[r.seed, "macro_f1"]) - r.macro_f1 for r in per_seed.itertuples()]
    per_seed["drop_auroc"] = [float(clean.loc[r.seed, "auroc"]) - r.auroc for r in per_seed.itertuples()]

    def seed_mean(store, condition):
        return np.mean([store[(condition, s)] for s in SEEDS], axis=0)

    summary = []
    clean_f1, clean_auc = seed_mean(boot_f1, "clean"), seed_mean(boot_auc, "clean")
    for condition in CONDITIONS:
        group = per_seed[per_seed.condition == condition]
        f1, auc = seed_mean(boot_f1, condition), seed_mean(boot_auc, condition)
        row = dict(condition=condition, perturbation=meta[condition][0], severity=meta[condition][1],
                   n_samples=N_ROWS, n_seeds=len(SEEDS),
                   macro_f1_mean=float(group.macro_f1.mean()), macro_f1_seed_sd=float(group.macro_f1.std(ddof=1)))
        row["macro_f1_ci95_low"], row["macro_f1_ci95_high"] = interval(f1)
        row["drop_macro_f1_mean"] = float(group.drop_macro_f1.mean())
        row["drop_macro_f1_ci95_low"], row["drop_macro_f1_ci95_high"] = (
            (0.0, 0.0) if condition == "clean" else interval(clean_f1 - f1))
        row["auroc_mean"] = float(group.auroc.mean())
        row["auroc_ci95_low"], row["auroc_ci95_high"] = interval(auc)
        row["drop_auroc_mean"] = float(group.drop_auroc.mean())
        row["drop_auroc_ci95_low"], row["drop_auroc_ci95_high"] = (
            (0.0, 0.0) if condition == "clean" else interval(clean_auc - auc))
        row["n_predicted_0_mean"] = float(group.n_predicted_0.mean())
        row["chance_macro_f1_mean"] = float(group.chance_macro_f1_mean.mean())
        row["macro_f1_at_clean_prediction_rate_mean"] = float(group.macro_f1_at_clean_prediction_rate.mean())
        summary.append(row)
    return per_seed, pd.DataFrame(summary)


def plot(summary: pd.DataFrame, labels: np.ndarray, out: Path) -> str:
    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    series, reference = "#2a78d6", "#8a8984"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface})
    majority = float(macro_f1(labels, np.ones_like(labels)))
    clean = summary[summary.condition == "clean"].iloc[0]
    panels = [("gaussian_blur", "Gaussian blur sigma (pixels at 224 x 224)", 1.0),
              ("occlusion", "Occluded share of the 224 x 224 input (%)", 100.0)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey="row", constrained_layout=True)
    for column, (perturbation, xlabel, scale) in enumerate(panels):
        part = pd.concat([clean.to_frame().T, summary[summary.perturbation == perturbation].sort_values("severity")])
        x = [0.0] + [float(v) * scale for v in part.severity.tolist()[1:]]
        label_x = (x[-2] + x[-1]) / 2  # reference labels sit in the widest gap, clear of the whiskers
        for row, (metric, title) in enumerate([("macro_f1", "Macro-F1 at threshold 0.5"), ("auroc", "AUROC (threshold-free)")]):
            ax = axes[row, column]
            y = part[metric + "_mean"].astype(float).to_numpy()
            low = y - part[metric + "_ci95_low"].astype(float).to_numpy()
            high = part[metric + "_ci95_high"].astype(float).to_numpy() - y
            ax.grid(axis="y", color=grid, linewidth=1)
            ax.set_axisbelow(True)
            if metric == "macro_f1":
                chance = part.chance_macro_f1_mean.astype(float).to_numpy()
                ax.plot(x, chance, color=reference, linewidth=2, marker="s", markersize=7,
                        markeredgecolor=surface, markeredgewidth=2, label="Chance at the same prediction rate")
                ax.axhline(majority, color=reference, linewidth=1)
                ax.annotate(f"always predict class 1 = {majority:.3f}", (label_x, majority), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", color=muted, fontsize=9)
                ax.set_ylim(0.38, 0.60)
            else:
                ax.axhline(0.5, color=reference, linewidth=1)
                ax.annotate("no ranking signal = 0.5", (label_x, 0.5), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", color=muted, fontsize=9)
                ax.set_ylim(0.38, 0.62)
            ax.errorbar(x, y, yerr=[low, high], color=series, linewidth=2, marker="o", markersize=9,
                        markeredgecolor=surface, markeredgewidth=2, elinewidth=1.5, capsize=4,
                        label="Image linear head, mean of 3 seeds")
            ax.set_xticks(x)
            ax.margins(x=0.06)
            ax.set_xlabel(xlabel)
            ax.set_title(f"{title} | {perturbation.replace('_', ' ')}", loc="left", fontsize=11, color=ink)
            if column == 0:
                ax.set_ylabel(title)
            if row == 0 and column == 0:
                ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=ink)
    fig.suptitle("Image linear head on 699 validation samples | whiskers: 95% paired bootstrap over samples",
                 fontsize=12, color=ink, x=0.01, ha="left")
    name = "uncertainty_curves.png"
    fig.savefig(out / name, dpi=180)
    plt.close(fig)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="Folder that holds predictions/<condition>/seed<seed>.csv")
    parser.add_argument("--out", type=Path, required=True, help="New directory; existing directories are refused")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261109, help="Seed of the resampling generator")
    args = parser.parse_args()
    if args.bootstrap < 100 or args.permutations < 100:
        parser.error("--bootstrap and --permutations must be at least 100")
    results, out = args.results_dir.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}. Choose a new --out directory.")
    labels, frames, hashes, meta = load_predictions(results)
    per_seed, summary = analyse(labels, frames, meta, args.bootstrap, args.permutations, args.seed)
    out.mkdir(parents=True, exist_ok=False)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    figure = plot(summary, labels, out)
    manifest = dict(
        scope="Supplementary uncertainty analysis of saved validation predictions; image linear head only.",
        n_samples=N_ROWS, seeds=SEEDS, conditions=CONDITIONS, class_counts={"0": int((labels == 0).sum()), "1": int((labels == 1).sum())},
        bootstrap_resamples=args.bootstrap, permutations=args.permutations, generator_seed=args.seed,
        interval="2.5th to 97.5th percentile of the three-seed mean over paired sample resamples; "
                 "the same resampled sample IDs are used for every seed and condition",
        drop_definition="clean minus perturbed, paired within each resample and seed",
        chance_reference="Macro-F1 of the saved predicted labels against permuted labels",
        rate_matched_definition="class 0 is assigned to as many lowest-probability samples as that seed predicts "
                                "as class 0 on clean; uses no labels; diagnostic only, never a reported score",
        limits=["Checkpoints were selected by best validation Macro-F1 on this same split, so clean scores are "
                "optimistic and drops are biased upward; nothing here corrects for that selection.",
                "Fixed checkpoints and one occlusion placement per sample (perturbation seed 2026); "
                "no multiple-comparison correction.",
                "Gray input gives one identical prediction for every sample, so AUROC and the rate-matched "
                "score are undefined (NaN) and its Macro-F1 equals a constant-class baseline by construction."],
        training_performed=False, test_scored=False, threshold_tuned=False,
        input_sha256=hashes,
        output_sha256={name: sha256(out / name) for name in ["per_seed.csv", "summary.csv", figure]})
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shown = summary[["condition", "macro_f1_mean", "macro_f1_ci95_low", "macro_f1_ci95_high", "drop_macro_f1_mean",
                     "drop_macro_f1_ci95_low", "drop_macro_f1_ci95_high", "auroc_mean", "n_predicted_0_mean"]]
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"UNCERTAINTY ANALYSIS OK: {out}")


if __name__ == "__main__":
    main()
