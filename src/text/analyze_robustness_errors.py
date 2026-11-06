import argparse
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser(
    description="Analyze prediction changes under text corruption."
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


if not CLEAN_PATH.exists():
    raise FileNotFoundError(
        f"Missing clean predictions: {CLEAN_PATH}"
    )

if not CORRUPTED_TEXT_PATH.exists():
    raise FileNotFoundError(
        f"Missing corrupted text: {CORRUPTED_TEXT_PATH}"
    )


clean_df = pd.read_csv(
    CLEAN_PATH
)

corrupted_text_df = pd.read_csv(
    CORRUPTED_TEXT_PATH
)


if len(clean_df) != 699:
    raise ValueError(
        f"Expected 699 clean predictions, "
        f"found {len(clean_df)}."
    )


if not clean_df["sample_id"].is_unique:
    raise ValueError(
        "Clean prediction sample IDs are not unique."
    )


clean_df = clean_df[
    [
        "sample_id",
        "true_label",
        "predicted_label",
        "probability_1"
    ]
].copy()


clean_df = clean_df.rename(
    columns={
        "predicted_label":
            "clean_predicted_label",

        "probability_1":
            "clean_probability_1"
    }
)


clean_df["clean_correct"] = (
    clean_df["true_label"]
    ==
    clean_df["clean_predicted_label"]
)


conditions = [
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


analysis_frames = []

summary_rows = []


for condition in conditions:

    prediction_path = (
        ROBUSTNESS_DIR
        / f"predictions_{condition}.csv"
    )

    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Missing predictions: {prediction_path}"
        )


    perturbed_predictions = pd.read_csv(
        prediction_path
    )


    if len(perturbed_predictions) != 699:
        raise ValueError(
            f"{condition}: expected 699 predictions, "
            f"found {len(perturbed_predictions)}."
        )


    perturbation = condition.rsplit(
        "_",
        1
    )[0]


    rate_text = condition.rsplit(
        "_",
        1
    )[1]


    rate = (
        int(
            rate_text.replace(
                "pct",
                ""
            )
        )
        /
        100
    )


    text_subset = (
        corrupted_text_df[
            (
                corrupted_text_df[
                    "perturbation"
                ]
                ==
                perturbation
            )
            &
            (
                corrupted_text_df[
                    "rate"
                ].round(4)
                ==
                round(rate, 4)
            )
        ]
        [
            [
                "sample_id",
                "original_text",
                "perturbed_text"
            ]
        ]
        .copy()
    )


    perturbed_predictions = (
        perturbed_predictions[
            [
                "sample_id",
                "true_label",
                "predicted_label",
                "probability_1"
            ]
        ]
        .rename(
            columns={
                "predicted_label":
                    "perturbed_predicted_label",

                "probability_1":
                    "perturbed_probability_1"
            }
        )
    )


    merged = (
        clean_df
        .merge(
            perturbed_predictions,
            on=[
                "sample_id",
                "true_label"
            ],
            how="inner",
            validate="one_to_one"
        )
        .merge(
            text_subset,
            on="sample_id",
            how="left",
            validate="one_to_one"
        )
    )


    if len(merged) != 699:
        raise ValueError(
            f"{condition}: expected 699 merged rows, "
            f"found {len(merged)}."
        )


    merged["perturbed_correct"] = (
        merged["true_label"]
        ==
        merged["perturbed_predicted_label"]
    )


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


    merged["change_type"] = (
        merged.apply(
            classify_change,
            axis=1
        )
    )


    merged["probability_change"] = (
        merged["perturbed_probability_1"]
        -
        merged["clean_probability_1"]
    )


    merged.insert(
        0,
        "condition",
        condition
    )

    merged.insert(
        1,
        "perturbation",
        perturbation
    )

    merged.insert(
        2,
        "rate",
        rate
    )


    analysis_frames.append(
        merged
    )


    counts = (
        merged[
            "change_type"
        ]
        .value_counts()
    )


    summary_rows.append(
        {
            "condition":
                condition,

            "perturbation":
                perturbation,

            "rate":
                rate,

            "stayed_correct":
                int(
                    counts.get(
                        "stayed_correct",
                        0
                    )
                ),

            "corruption_hurt":
                int(
                    counts.get(
                        "corruption_hurt",
                        0
                    )
                ),

            "corruption_helped":
                int(
                    counts.get(
                        "corruption_helped",
                        0
                    )
                ),

            "stayed_wrong":
                int(
                    counts.get(
                        "stayed_wrong",
                        0
                    )
                )
        }
    )


analysis_df = pd.concat(
    analysis_frames,
    ignore_index=True
)


summary_df = pd.DataFrame(
    summary_rows
)


analysis_df.to_csv(
    OUTPUT_PATH,
    index=False
)


summary_df.to_csv(
    SUMMARY_PATH,
    index=False
)


print(
    "\nROBUSTNESS ERROR SUMMARY"
)

print(
    summary_df.to_string(
        index=False
    )
)


print(
    "\nSaved detailed analysis to:",
    OUTPUT_PATH
)

print(
    "Saved summary to:",
    SUMMARY_PATH
)