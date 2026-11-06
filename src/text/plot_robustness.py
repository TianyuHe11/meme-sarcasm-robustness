import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


parser = argparse.ArgumentParser(
    description="Create robustness plots for a text-model run."
)

parser.add_argument(
    "--run_id",
    required=True,
    help="Run directory name under outputs/text/."
)

args = parser.parse_args()


RUN_DIR = (
    Path("outputs")
    / "text"
    / args.run_id
)

ROBUSTNESS_DIR = (
    RUN_DIR
    / "robustness"
)

SUMMARY_PATH = (
    ROBUSTNESS_DIR
    / "robustness_summary.csv"
)


if not SUMMARY_PATH.exists():
    raise FileNotFoundError(
        f"Missing robustness summary: {SUMMARY_PATH}"
    )


df = pd.read_csv(
    SUMMARY_PATH
)


# ============================================================
# CLEAN SCORE
# ============================================================

clean_row = df[
    df["condition"] == "clean"
]

if len(clean_row) != 1:
    raise ValueError(
        "Expected exactly one clean result."
    )

clean_macro_f1 = float(
    clean_row.iloc[0]["macro_f1"]
)


# ============================================================
# PERTURBED RESULTS
# ============================================================

perturbed = df[
    df["condition"] != "clean"
].copy()


PERTURBATION_LABELS = {
    "char_delete":
        "Character deletion",

    "char_substitute":
        "Character substitution",

    "word_delete":
        "Word deletion",
}


# ============================================================
# PLOT 1: MACRO-F1
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)


for perturbation in [
    "char_delete",
    "char_substitute",
    "word_delete"
]:

    subset = (
        perturbed[
            perturbed["perturbation"]
            == perturbation
        ]
        .sort_values("rate")
    )

    ax.plot(
        subset["rate"] * 100,
        subset["macro_f1"],
        marker="o",
        label=PERTURBATION_LABELS[
            perturbation
        ]
    )


ax.axhline(
    clean_macro_f1,
    linestyle="--",
    label="Clean"
)


ax.set_xlabel(
    "Perturbation rate (%)"
)

ax.set_ylabel(
    "Macro-F1"
)

ax.set_title(
    f"Text Robustness — {args.run_id}"
)

ax.set_xticks(
    [5, 10, 20]
)

ax.legend()

fig.tight_layout()


macro_path = (
    ROBUSTNESS_DIR
    / "robustness_macro_f1.png"
)


fig.savefig(
    macro_path,
    dpi=200
)

plt.close(fig)


# ============================================================
# PLOT 2: DEGRADATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)


for perturbation in [
    "char_delete",
    "char_substitute",
    "word_delete"
]:

    subset = (
        perturbed[
            perturbed["perturbation"]
            == perturbation
        ]
        .sort_values("rate")
    )

    ax.plot(
        subset["rate"] * 100,
        subset[
            "macro_f1_degradation"
        ],
        marker="o",
        label=PERTURBATION_LABELS[
            perturbation
        ]
    )


ax.axhline(
    0,
    linestyle="--"
)


ax.set_xlabel(
    "Perturbation rate (%)"
)

ax.set_ylabel(
    "Macro-F1 degradation"
)

ax.set_title(
    f"Robustness Degradation — {args.run_id}"
)

ax.set_xticks(
    [5, 10, 20]
)

ax.legend()

fig.tight_layout()


degradation_path = (
    ROBUSTNESS_DIR
    / "robustness_degradation.png"
)


fig.savefig(
    degradation_path,
    dpi=200
)

plt.close(fig)


# ============================================================
# PLOT 3: CLASS F1
# ============================================================

conditions = [
    "clean",
    "char_delete_5pct",
    "char_delete_10pct",
    "char_delete_20pct",
    "char_substitute_5pct",
    "char_substitute_10pct",
    "char_substitute_20pct",
    "word_delete_5pct",
    "word_delete_10pct",
    "word_delete_20pct",
]


plot_df = (
    df
    .set_index("condition")
    .loc[conditions]
    .reset_index()
)


x = range(
    len(plot_df)
)


fig, ax = plt.subplots(
    figsize=(12, 5)
)


ax.plot(
    x,
    plot_df["f1_0"],
    marker="o",
    label="Class 0 — Not sarcastic"
)


ax.plot(
    x,
    plot_df["f1_1"],
    marker="o",
    label="Class 1 — Sarcastic"
)


ax.set_xticks(
    list(x)
)

ax.set_xticklabels(
    plot_df["condition"],
    rotation=45,
    ha="right"
)

ax.set_ylabel(
    "F1"
)

ax.set_title(
    f"Per-Class Robustness — {args.run_id}"
)

ax.legend()

fig.tight_layout()


class_path = (
    ROBUSTNESS_DIR
    / "robustness_per_class_f1.png"
)


fig.savefig(
    class_path,
    dpi=200
)

plt.close(fig)


# ============================================================
# DONE
# ============================================================

print(
    "Saved:",
    macro_path
)

print(
    "Saved:",
    degradation_path
)

print(
    "Saved:",
    class_path
)