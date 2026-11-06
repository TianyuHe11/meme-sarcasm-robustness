import json
from pathlib import Path

import pandas as pd


RUN_IDS = [
    "distilbert_frozen_seed42",
    "distilbert_frozen_seed43",
    "distilbert_frozen_seed44",
]


rows = []


for run_id in RUN_IDS:

    run_dir = (
        Path("outputs")
        / "text"
        / run_id
    )

    metrics_path = (
        run_dir
        / "metrics_validation.json"
    )

    training_info_path = (
        run_dir
        / "training_info.json"
    )

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing metrics: {metrics_path}"
        )

    if not training_info_path.exists():
        raise FileNotFoundError(
            f"Missing training info: {training_info_path}"
        )

    with open(
        metrics_path,
        "r"
    ) as file:
        metrics = json.load(file)

    with open(
        training_info_path,
        "r"
    ) as file:
        training_info = json.load(file)

    rows.append(
        {
            "run_id":
                run_id,

            "seed":
                metrics["seed"],

            "macro_f1":
                metrics["macro_f1"],

            "accuracy":
                metrics["accuracy"],

            "precision_0":
                metrics["precision_0"],

            "recall_0":
                metrics["recall_0"],

            "f1_0":
                metrics["f1_0"],

            "precision_1":
                metrics["precision_1"],

            "recall_1":
                metrics["recall_1"],

            "f1_1":
                metrics["f1_1"],

            "best_epoch":
                training_info.get(
                    "best_epoch"
                ),

            "training_seconds":
                training_info[
                    "training_seconds"
                ]
        }
    )


results_df = pd.DataFrame(
    rows
)


mean_row = {
    "run_id":
        "mean",

    "seed":
        "",

    "macro_f1":
        results_df[
            "macro_f1"
        ].mean(),

    "accuracy":
        results_df[
            "accuracy"
        ].mean(),

    "precision_0":
        results_df[
            "precision_0"
        ].mean(),

    "recall_0":
        results_df[
            "recall_0"
        ].mean(),

    "f1_0":
        results_df[
            "f1_0"
        ].mean(),

    "precision_1":
        results_df[
            "precision_1"
        ].mean(),

    "recall_1":
        results_df[
            "recall_1"
        ].mean(),

    "f1_1":
        results_df[
            "f1_1"
        ].mean(),

    "best_epoch":
        "",

    "training_seconds":
        results_df[
            "training_seconds"
        ].mean()
}


std_row = {
    "run_id":
        "std",

    "seed":
        "",

    "macro_f1":
        results_df[
            "macro_f1"
        ].std(),

    "accuracy":
        results_df[
            "accuracy"
        ].std(),

    "precision_0":
        results_df[
            "precision_0"
        ].std(),

    "recall_0":
        results_df[
            "recall_0"
        ].std(),

    "f1_0":
        results_df[
            "f1_0"
        ].std(),

    "precision_1":
        results_df[
            "precision_1"
        ].std(),

    "recall_1":
        results_df[
            "recall_1"
        ].std(),

    "f1_1":
        results_df[
            "f1_1"
        ].std(),

    "best_epoch":
        "",

    "training_seconds":
        results_df[
            "training_seconds"
        ].std()
}


summary_df = pd.concat(
    [
        results_df,
        pd.DataFrame(
            [
                mean_row,
                std_row
            ]
        )
    ],
    ignore_index=True
)


output_dir = Path(
    "Team_Review/text"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


output_path = (
    output_dir
    / "frozen_baseline_three_seed_summary.csv"
)


summary_df.to_csv(
    output_path,
    index=False
)


print(
    summary_df.to_string(
        index=False
    )
)


print(
    "\nSaved:",
    output_path
)