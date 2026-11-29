import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.common.data import load_split
from src.common.metrics import (
    compute_metrics,
    predictions_frame,
)
from src.common.reproducibility import (
    get_device,
    set_seed,
)

from src.text.dataset import MemeTextDataset
from src.text.model import DistilBertSarcasmClassifier
from src.text.perturbations import (
    PERTURBATION_SEED,
    perturb_text,
)


# ============================================================
# SETTINGS
# ============================================================

PERTURBATIONS = [
    "char_delete",
    "char_substitute",
    "word_delete",
]

RATES = [
    0.05,
    0.10,
    0.20,
]


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Evaluate text-model robustness "
        "under deterministic text perturbations."
    )
)

parser.add_argument(
    "--run_id",
    required=True,
    help="Text run directory name under outputs/text/."
)

parser.add_argument(
    "--data_dir",
    default=None,
    help=(
        "Path to MMSoc_Memotion_exported. "
        "If omitted, MEMOTION_DATA_DIR is used."
    )
)

parser.add_argument(
    "--perturb_seed",
    type=int,
    default=PERTURBATION_SEED,
    help="Fixed perturbation seed."
)

args = parser.parse_args()


# ============================================================
# PATHS
# ============================================================

RUN_DIR = Path("outputs") / "text" / args.run_id

CONFIG_PATH = RUN_DIR / "config.json"

CHECKPOINT_PATH = RUN_DIR / "best_model.pt"

ROBUSTNESS_DIR = RUN_DIR / "robustness"


if not RUN_DIR.exists():
    raise FileNotFoundError(
        f"Run directory does not exist: {RUN_DIR}"
    )

if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        f"Missing config file: {CONFIG_PATH}"
    )

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Missing checkpoint: {CHECKPOINT_PATH}"
    )


ROBUSTNESS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIG
# ============================================================

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)


SEED = config["seed"]

BATCH_SIZE = config["batch_size"]

MAX_LENGTH = config["max_length"]

THRESHOLD = config["threshold"]

MODEL_NAME = "distilbert"

SPLIT = "validation"

ENCODER_MODE = (
    "frozen"
    if config["freeze_encoder"]
    else "fine_tuned"
)


# ============================================================
# REPRODUCIBILITY / DEVICE
# ============================================================

set_seed(SEED)

device = get_device()

print("Using device:", device)

print("Model run:", args.run_id)

print("Encoder mode:", ENCODER_MODE)

print("Model seed:", SEED)

print("Perturbation seed:", args.perturb_seed)


# ============================================================
# DATA
# ============================================================

validation_df = load_split(
    SPLIT,
    args.data_dir
)

if len(validation_df) != 699:
    raise ValueError(
        f"Expected 699 validation samples, "
        f"found {len(validation_df)}."
    )

if not validation_df["sample_id"].is_unique:
    raise ValueError(
        "Validation sample IDs are not unique."
    )


clean_validation_df = (
    validation_df
    .copy()
    .reset_index(drop=True)
)

N_SAMPLES = len(clean_validation_df)


# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    config["model_id"],
    revision=config["revision"]
)


# ============================================================
# MODEL
# ============================================================

model = DistilBertSarcasmClassifier(
    freeze_encoder=config["freeze_encoder"]
)

model.load_state_dict(
    torch.load(
        CHECKPOINT_PATH,
        map_location=device
    )
)

model = model.to(device)

model.eval()


# ============================================================
# EXPERIMENT METADATA
# ============================================================

def experiment_metadata(
    condition,
    perturbation,
    rate
):

    return {
        "model_name": MODEL_NAME,
        "split": SPLIT,
        "seed": SEED,
        "run_id": args.run_id,
        "encoder_mode": ENCODER_MODE,
        "condition": condition,
        "perturbation": perturbation,
        "rate": rate,
        "perturbation_seed": args.perturb_seed,
    }


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def evaluate_dataframe(
    dataframe,
    condition_name,
    perturbation,
    rate
):

    dataset = MemeTextDataset(
        dataframe,
        tokenizer,
        max_length=MAX_LENGTH
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_sample_ids = []

    with torch.no_grad():

        for batch in loader:

            input_ids = (
                batch["input_ids"]
                .to(device)
            )

            attention_mask = (
                batch["attention_mask"]
                .to(device)
            )

            labels = (
                batch["labels"]
                .to(device)
            )

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            probability_1 = probabilities[:, 1]

            predictions = (
                probability_1 >= THRESHOLD
            ).long()

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probability_1.cpu().tolist()
            )

            all_sample_ids.extend(
                batch["sample_id"]
            )

    if len(all_sample_ids) != N_SAMPLES:
        raise ValueError(
            f"{condition_name}: "
            f"expected {N_SAMPLES} predictions, "
            f"got {len(all_sample_ids)}."
        )

    if all_sample_ids != dataframe["sample_id"].tolist():
        raise ValueError(
            f"{condition_name}: prediction IDs are misaligned."
        )

    metrics = compute_metrics(
        all_labels,
        all_predictions
    )

    predictions_df = predictions_frame(
        sample_ids=all_sample_ids,
        y_true=all_labels,
        y_pred=all_predictions,
        prob1=all_probabilities,
        model_name=MODEL_NAME,
        split=SPLIT,
        seed=SEED
    )

    metadata = experiment_metadata(
        condition_name,
        perturbation,
        rate
    )

    for key, value in metadata.items():
        predictions_df[key] = value

    return metrics, predictions_df


# ============================================================
# SUMMARY FUNCTION
# ============================================================

def make_summary_row(
    metrics,
    condition,
    perturbation,
    rate,
    degradation,
    n_unchanged
):

    return {
        **experiment_metadata(
            condition,
            perturbation,
            rate
        ),

        # Retain the existing summary field for compatibility.
        "perturb_seed": args.perturb_seed,

        "n_samples": N_SAMPLES,

        "n_unchanged": n_unchanged,

        "unchanged_fraction": (
            n_unchanged / N_SAMPLES
        ),

        "macro_f1": metrics["macro_f1"],

        "macro_f1_degradation": degradation,

        "accuracy": metrics["accuracy"],

        "precision_0": metrics["precision_0"],

        "recall_0": metrics["recall_0"],

        "f1_0": metrics["f1_0"],

        "precision_1": metrics["precision_1"],

        "recall_1": metrics["recall_1"],

        "f1_1": metrics["f1_1"],
    }


# ============================================================
# CLEAN EVALUATION
# ============================================================

print("\nEvaluating clean validation text...")


clean_metrics, clean_predictions = evaluate_dataframe(
    clean_validation_df,
    condition_name="clean",
    perturbation="none",
    rate=0.0
)

clean_predictions.to_csv(
    ROBUSTNESS_DIR / "predictions_clean.csv",
    index=False
)

clean_macro_f1 = clean_metrics["macro_f1"]

summary_rows = [
    make_summary_row(
        metrics=clean_metrics,
        condition="clean",
        perturbation="none",
        rate=0.0,
        degradation=0.0,
        n_unchanged=N_SAMPLES
    )
]


# ============================================================
# PERTURBATION EVALUATION
# ============================================================

corrupted_text_frames = []


for perturbation in PERTURBATIONS:

    for rate in RATES:

        condition_name = (
            f"{perturbation}_"
            f"{int(rate * 100)}pct"
        )

        print("\nEvaluating:", condition_name)

        perturbed_df = clean_validation_df.copy()

        perturbed_texts = []

        for _, row in clean_validation_df.iterrows():

            perturbed_text = perturb_text(
                text=row["text_input"],
                sample_id=row["sample_id"],
                perturbation=perturbation,
                rate=rate,
                seed=args.perturb_seed
            )

            perturbed_texts.append(
                perturbed_text
            )

        perturbed_df["text_input"] = perturbed_texts

        # Confirm sample alignment did not change.

        if (
            perturbed_df["sample_id"].tolist()
            !=
            clean_validation_df["sample_id"].tolist()
        ):
            raise ValueError(
                f"{condition_name}: sample IDs changed."
            )

        # Count exact text matches before and after corruption.

        n_unchanged = int(
            (
                clean_validation_df["text_input"]
                ==
                perturbed_df["text_input"]
            ).sum()
        )

        print(
            f"Unchanged texts: "
            f"{n_unchanged}/{N_SAMPLES} "
            f"({n_unchanged / N_SAMPLES:.1%})"
        )

        metrics, predictions_df = evaluate_dataframe(
            perturbed_df,
            condition_name,
            perturbation,
            rate
        )

        degradation = (
            clean_macro_f1
            -
            metrics["macro_f1"]
        )

        summary_rows.append(
            make_summary_row(
                metrics=metrics,
                condition=condition_name,
                perturbation=perturbation,
                rate=rate,
                degradation=degradation,
                n_unchanged=n_unchanged
            )
        )

        predictions_df.to_csv(
            ROBUSTNESS_DIR
            / f"predictions_{condition_name}.csv",
            index=False
        )

        # Preserve the existing shared corrupted-text schema.

        corrupted_text_frame = pd.DataFrame(
            {
                "sample_id":
                    clean_validation_df["sample_id"],

                "true_label":
                    clean_validation_df["sarcasm_binary"],

                "original_text":
                    clean_validation_df["text_input"],

                "perturbed_text":
                    perturbed_df["text_input"],

                "perturbation":
                    perturbation,

                "rate":
                    rate,

                "perturb_seed":
                    args.perturb_seed
            }
        )

        corrupted_text_frames.append(
            corrupted_text_frame
        )


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    summary_rows
)

summary_path = (
    ROBUSTNESS_DIR
    / "robustness_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ============================================================
# SAVE SHARED CORRUPTED TEXT
# ============================================================

all_corrupted_text = pd.concat(
    corrupted_text_frames,
    ignore_index=True
)

expected_rows = (
    N_SAMPLES
    * len(PERTURBATIONS)
    * len(RATES)
)

if len(all_corrupted_text) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} corrupted texts, "
        f"found {len(all_corrupted_text)}."
    )

corrupted_text_path = (
    ROBUSTNESS_DIR
    / "corrupted_validation_text.csv"
)

all_corrupted_text.to_csv(
    corrupted_text_path,
    index=False
)


# ============================================================
# SAVE PERTURBATION PROTOCOL
# ============================================================

protocol = {
    "perturbation_seed":
        args.perturb_seed,

    "rates":
        RATES,

    "perturbations":
        PERTURBATIONS,

    "character_rate_denominator":
        (
            "Number of non-whitespace "
            "characters in text_input."
        ),

    "word_rate_denominator":
        (
            "Number of whitespace-separated "
            "words in text_input."
        ),

    "count_rule":
        "round(rate * eligible_count)",

    "character_deletion_rule":
        (
            "Randomly delete selected "
            "non-whitespace characters."
        ),

    "character_substitution_rule":
        (
            "Replace selected non-whitespace "
            "characters with a randomly chosen "
            "ASCII letter or digit different "
            "from the original character."
        ),

    "word_deletion_rule":
        (
            "Randomly remove selected "
            "whitespace-separated words."
        ),

    "empty_text_handling":
        "[NO_TEXT]",

    "missing_text_preservation":
        (
            "Missing or blank text is normalized "
            "to [NO_TEXT]. The placeholder is "
            "returned unchanged for all perturbations."
        ),

    "unchanged_text_definition":
        (
            "An example is unchanged when its "
            "original and perturbed text strings "
            "are exactly equal."
        ),

    "unchanged_count_handling":
        (
            "Unchanged examples are included in "
            "all evaluation metrics. Rounding may "
            "result in zero modified units, "
            "especially for short texts."
        ),

    "prediction_metadata":
        {
            "seed":
                "Model training seed.",

            "perturbation_seed":
                "Text perturbation generation seed.",

            "rate":
                "Requested perturbation severity from 0 to 1.",

            "clean_condition":
                "perturbation=none, rate=0.0"
        },

    "sample_alignment":
        (
            "Original validation sample_id "
            "and row order are preserved."
        ),

    "image_handling":
        (
            "Images are unchanged. "
            "Multimodal evaluation should use "
            "the same sample_id and perturbed_text."
        )
}

protocol_path = (
    ROBUSTNESS_DIR
    / "perturbation_protocol.json"
)

with open(protocol_path, "w") as file:

    json.dump(
        protocol,
        file,
        indent=4
    )


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 80)

print("ROBUSTNESS RESULTS")

print("=" * 80)

print(
    summary_df[
        [
            "condition",
            "n_samples",
            "n_unchanged",
            "macro_f1",
            "macro_f1_degradation",
            "accuracy",
            "f1_0",
            "f1_1"
        ]
    ].to_string(index=False)
)

print(
    "\nSummary saved to:",
    summary_path
)

print(
    "Shared corrupted text saved to:",
    corrupted_text_path
)

print(
    "Perturbation protocol saved to:",
    protocol_path
)