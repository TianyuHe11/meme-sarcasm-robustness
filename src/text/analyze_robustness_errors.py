import argparse
from pathlib import Path

import pandas as pd


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Analyze prediction changes under text corruption."
    )
)

parser.add_argument(
    "--run_id",
    required=True,
    help="Run directory name under outputs/text/."
)

args = parser.parse_args()


# ============================================================
# PATHS
# ============================================================

RUN_DIR = Path("outputs") / "text" / args.run_id

ROBUSTNESS_DIR = RUN_DIR / "robustness"

CLEAN_PATH = (
    ROBUSTNESS_DIR
    / "predictions_clean.csv"
)

CORRUPTED_TEXT_PATH = (
    ROBUSTNESS_DIR
    / "corrupted_validation_text.csv"
)

OUTPUT_PATH = (
    ROBUSTNESS_DIR
    / "robustness_error_analysis.csv"
)

SUMMARY_PATH = (
    ROBUSTNESS_DIR
    / "robustness_error_summary.csv"
)


# ============================================================
# SETTINGS
# ============================================================

N_SAMPLES = 699

METADATA_COLUMNS = [
    "model_name",
    "split",
    "seed",
    "run_id",
    "encoder_mode",
    "condition",
    "perturbation",
    "rate",
    "perturbation_seed"
]

MODEL_METADATA_COLUMNS = [
    "model_name",
    "split",
    "seed",
    "run_id",
    "encoder_mode",
    "perturbation_seed"
]

PREDICTION_COLUMNS = [
    "sample_id",
    "true_label",
    "predicted_label",
    "probability_1"
]

CONDITIONS = [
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


# ============================================================
# VALIDATION FUNCTIONS
# ============================================================

def load_predictions(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing predictions: {path}"
        )

    dataframe = pd.read_csv(path)

    required_columns = (
        PREDICTION_COLUMNS
        + METADATA_COLUMNS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{path}: missing columns "
            f"{missing_columns}"
        )

    if len(dataframe) != N_SAMPLES:
        raise ValueError(
            f"{path}: expected {N_SAMPLES} predictions, "
            f"found {len(dataframe)}."
        )

    if not dataframe["sample_id"].is_unique:
        raise ValueError(
            f"{path}: duplicate sample IDs."
        )

    if dataframe[required_columns].isna().any().any():
        raise ValueError(
            f"{path}: missing prediction values."
        )

    return dataframe


def extract_metadata(dataframe):

    metadata = {}

    for column in METADATA_COLUMNS:

        values = dataframe[column].unique()

        if len(values) != 1:
            raise ValueError(
                f"Expected one unique value for {column}."
            )

        metadata[column] = values[0]

    return metadata


def classify_change(row):

    if (
        row["clean_correct"]
        and row["perturbed_correct"]
    ):
        return "stayed_correct"

    if (
        row["clean_correct"]
        and not row["perturbed_correct"]
    ):
        return "corruption_hurt"

    if (
        not row["clean_correct"]
        and row["perturbed_correct"]
    ):
        return "corruption_helped"

    return "stayed_wrong"


# ============================================================
# LOAD CLEAN PREDICTIONS
# ============================================================

clean_predictions = load_predictions(
    CLEAN_PATH
)

clean_metadata = extract_metadata(
    clean_predictions
)

if clean_metadata["condition"] != "clean":
    raise ValueError(
        "Expected clean predictions."
    )

if clean_metadata["perturbation"] != "none":
    raise ValueError(
        "Unexpected clean perturbation."
    )

if clean_metadata["rate"] != 0.0:
    raise ValueError(
        "Unexpected clean perturbation rate."
    )

if clean_metadata["run_id"] != args.run_id:
    raise ValueError(
        "Clean prediction run ID does not match."
    )

if clean_metadata["split"] != "validation":
    raise ValueError(
        "Expected validation predictions."
    )


clean_df = (
    clean_predictions[PREDICTION_COLUMNS]
    .copy()
    .rename(
        columns={
            "predicted_label":
                "clean_predicted_label",

            "probability_1":
                "clean_probability_1"
        }
    )
)

clean_df["clean_correct"] = (
    clean_df["true_label"]
    ==
    clean_df["clean_predicted_label"]
)


# ============================================================
# LOAD CORRUPTED TEXT
# ============================================================

if not CORRUPTED_TEXT_PATH.exists():
    raise FileNotFoundError(
        f"Missing corrupted text: {CORRUPTED_TEXT_PATH}"
    )

corrupted_text_df = pd.read_csv(
    CORRUPTED_TEXT_PATH,
    keep_default_na=False
)

expected_text_rows = (
    N_SAMPLES * len(CONDITIONS)
)

if len(corrupted_text_df) != expected_text_rows:
    raise ValueError(
        f"Expected {expected_text_rows} corrupted texts, "
        f"found {len(corrupted_text_df)}."
    )


# ============================================================
# ANALYZE EACH CONDITION
# ============================================================

analysis_frames = []

summary_rows = []


for condition in CONDITIONS:

    prediction_path = (
        ROBUSTNESS_DIR
        / f"predictions_{condition}.csv"
    )

    perturbed_predictions = load_predictions(
        prediction_path
    )

    metadata = extract_metadata(
        perturbed_predictions
    )

    if metadata["condition"] != condition:
        raise ValueError(
            f"{condition}: condition metadata mismatch."
        )

    for column in MODEL_METADATA_COLUMNS:

        if metadata[column] != clean_metadata[column]:

            raise ValueError(
                f"{condition}: inconsistent "
                f"experiment metadata for {column}."
            )

    perturbation = metadata["perturbation"]

    rate = float(metadata["rate"])

    perturbation_seed = metadata[
        "perturbation_seed"
    ]

    expected_condition = (
        f"{perturbation}_"
        f"{round(rate * 100)}pct"
    )

    if expected_condition != condition:
        raise ValueError(
            f"{condition}: perturbation metadata mismatch."
        )

    # Match the exact perturbation condition and seed.

    text_subset = (
        corrupted_text_df[
            (
                corrupted_text_df["perturbation"]
                ==
                perturbation
            )
            &
            (
                corrupted_text_df["rate"].round(4)
                ==
                round(rate, 4)
            )
            &
            (
                corrupted_text_df["perturb_seed"]
                ==
                perturbation_seed
            )
        ][
            [
                "sample_id",
                "true_label",
                "original_text",
                "perturbed_text"
            ]
        ].copy()
    )

    if len(text_subset) != N_SAMPLES:
        raise ValueError(
            f"{condition}: expected {N_SAMPLES} texts, "
            f"found {len(text_subset)}."
        )

    if not text_subset["sample_id"].is_unique:
        raise ValueError(
            f"{condition}: duplicate text sample IDs."
        )

    perturbed_df = (
        perturbed_predictions[PREDICTION_COLUMNS]
        .copy()
        .rename(
            columns={
                "predicted_label":
                    "perturbed_predicted_label",

                "probability_1":
                    "perturbed_probability_1"
            }
        )
    )

    # Match by sample ID and ground-truth label.

    merged = (
        clean_df
        .merge(
            perturbed_df,
            on=[
                "sample_id",
                "true_label"
            ],
            how="inner",
            validate="one_to_one"
        )
        .merge(
            text_subset,
            on=[
                "sample_id",
                "true_label"
            ],
            how="inner",
            validate="one_to_one"
        )
    )

    if len(merged) != N_SAMPLES:
        raise ValueError(
            f"{condition}: expected {N_SAMPLES} merged rows, "
            f"found {len(merged)}."
        )

    merged["perturbed_correct"] = (
        merged["true_label"]
        ==
        merged["perturbed_predicted_label"]
    )

    merged["change_type"] = merged.apply(
        classify_change,
        axis=1
    )

    merged["probability_change"] = (
        merged["perturbed_probability_1"]
        -
        merged["clean_probability_1"]
    )

    merged["text_unchanged"] = (
        merged["original_text"]
        ==
        merged["perturbed_text"]
    )

    # Preserve experiment metadata in every analysis row.

    for column in reversed(METADATA_COLUMNS):

        merged.insert(
            0,
            column,
            metadata[column]
        )

    analysis_frames.append(
        merged
    )

    counts = (
        merged["change_type"]
        .value_counts()
    )

    n_unchanged = int(
        merged["text_unchanged"].sum()
    )

    summary_rows.append(
        {
            **metadata,

            "n_samples":
                len(merged),

            "n_unchanged":
                n_unchanged,

            "unchanged_fraction":
                n_unchanged / len(merged),

            "stayed_correct":
                int(counts.get("stayed_correct", 0)),

            "corruption_hurt":
                int(counts.get("corruption_hurt", 0)),

            "corruption_helped":
                int(counts.get("corruption_helped", 0)),

            "stayed_wrong":
                int(counts.get("stayed_wrong", 0))
        }
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

analysis_df = pd.concat(
    analysis_frames,
    ignore_index=True
)

summary_df = pd.DataFrame(
    summary_rows
)

if len(analysis_df) != expected_text_rows:
    raise ValueError(
        "Unexpected number of error-analysis rows."
    )

analysis_df.to_csv(
    OUTPUT_PATH,
    index=False
)

summary_df.to_csv(
    SUMMARY_PATH,
    index=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\nROBUSTNESS ERROR SUMMARY")

print(
    summary_df[
        [
            "condition",
            "n_samples",
            "n_unchanged",
            "stayed_correct",
            "corruption_hurt",
            "corruption_helped",
            "stayed_wrong"
        ]
    ].to_string(index=False)
)

print(
    "\nSaved detailed analysis to:",
    OUTPUT_PATH
)

print(
    "Saved summary to:",
    SUMMARY_PATH
)