import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.common.data import load_split
from src.common.metrics import (
    class_weights_from_labels,
    compute_metrics,
    get_confusion_matrix,
    metrics_json,
    predictions_frame,
    save_confusion_matrix_png,
    save_json,
)
from src.common.reproducibility import get_device, set_seed

from src.text.dataset import MemeTextDataset
from src.text.model import DistilBertSarcasmClassifier


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Evaluate a trained DistilBERT text model."
)

parser.add_argument(
    "--run_id",
    required=True,
    help="Run directory name under outputs/text/."
)

parser.add_argument(
    "--data_dir",
    default=None,
    help=(
        "Path to MMSoc_Memotion_exported. "
        "If omitted, MEMOTION_DATA_DIR is used."
    )
)

args = parser.parse_args()


# ============================================================
# RUN DIRECTORY
# ============================================================

RUN_DIR = (
    Path("outputs")
    / "text"
    / args.run_id
)

CONFIG_PATH = (
    RUN_DIR
    / "config.json"
)

CHECKPOINT_PATH = (
    RUN_DIR
    / "best_model.pt"
)

TRAINING_INFO_PATH = (
    RUN_DIR
    / "training_info.json"
)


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

if not TRAINING_INFO_PATH.exists():
    raise FileNotFoundError(
        f"Missing training info: {TRAINING_INFO_PATH}"
    )


# ============================================================
# LOAD CONFIG
# ============================================================

with open(
    CONFIG_PATH,
    "r"
) as file:

    config = json.load(file)


with open(
    TRAINING_INFO_PATH,
    "r"
) as file:

    training_info = json.load(file)


SEED = config["seed"]
BATCH_SIZE = config["batch_size"]
MAX_LENGTH = config["max_length"]
THRESHOLD = config["threshold"]


# ============================================================
# REPRODUCIBILITY / DEVICE
# ============================================================

set_seed(SEED)

device = get_device()


print(
    "Using device:",
    device
)

print(
    "Run ID:",
    args.run_id
)

print(
    "Seed:",
    SEED
)

print(
    "Encoder mode:",
    config.get(
        "encoder_mode",
        (
            "frozen"
            if config["freeze_encoder"]
            else "fine_tuned"
        )
    )
)


# ============================================================
# DATA
# ============================================================

train_df = load_split(
    "train",
    args.data_dir
)

validation_df = load_split(
    "validation",
    args.data_dir
)


print(
    "Validation samples:",
    len(validation_df)
)


if len(validation_df) != 699:
    raise ValueError(
        f"Expected 699 validation samples, "
        f"found {len(validation_df)}."
    )


# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    config["model_id"],
    revision=config["revision"]
)


# ============================================================
# DATASET / LOADER
# ============================================================

validation_dataset = MemeTextDataset(
    validation_df,
    tokenizer,
    max_length=MAX_LENGTH
)


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

weights = class_weights_from_labels(
    train_df["sarcasm_binary"]
)


class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(device)


print(
    "Class weights:",
    class_weights
)


criterion = nn.CrossEntropyLoss(
    weight=class_weights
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
# EVALUATION
# ============================================================

all_labels = []

all_predictions = []

all_probabilities = []

all_sample_ids = []


total_loss = 0.0

total_samples = 0


with torch.no_grad():

    for batch in validation_loader:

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


        loss = criterion(
            logits,
            labels
        )


        batch_size = labels.size(0)


        total_loss += (
            loss.item()
            *
            batch_size
        )


        total_samples += (
            batch_size
        )


        probabilities = torch.softmax(
            logits,
            dim=1
        )


        probability_1 = (
            probabilities[:, 1]
        )


        predictions = (
            probability_1
            >=
            THRESHOLD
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


# ============================================================
# BASIC VALIDATION CHECKS
# ============================================================

if len(all_labels) != 699:
    raise ValueError(
        f"Expected 699 labels, "
        f"got {len(all_labels)}."
    )


if len(all_predictions) != 699:
    raise ValueError(
        f"Expected 699 predictions, "
        f"got {len(all_predictions)}."
    )


if len(all_sample_ids) != 699:
    raise ValueError(
        f"Expected 699 sample IDs, "
        f"got {len(all_sample_ids)}."
    )


if len(set(all_sample_ids)) != 699:
    raise ValueError(
        "Validation sample IDs are not unique."
    )


# ============================================================
# METRICS
# ============================================================

validation_loss = (
    total_loss
    /
    total_samples
)


metrics = compute_metrics(
    all_labels,
    all_predictions
)


training_seconds = (
    training_info[
        "training_seconds"
    ]
)


encoder_mode = config.get(
    "encoder_mode",
    (
        "frozen"
        if config["freeze_encoder"]
        else "fine_tuned"
    )
)


metrics_output = metrics_json(
    model_name="distilbert",
    split="validation",
    seed=SEED,
    threshold=THRESHOLD,
    metrics=metrics,
    training_seconds=training_seconds,

    validation_loss=
        validation_loss,

    run_id=
        args.run_id,

    encoder_mode=
        encoder_mode,

    freeze_encoder=
        config["freeze_encoder"],

    model_id=
        config["model_id"],

    model_revision=
        config["revision"],

    best_epoch=
        training_info.get(
            "best_epoch"
        )
)


# ============================================================
# SAVE METRICS
# ============================================================

save_json(
    metrics_output,
    RUN_DIR
    /
    "metrics_validation.json"
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions_df = predictions_frame(
    sample_ids=all_sample_ids,
    y_true=all_labels,
    y_pred=all_predictions,
    prob1=all_probabilities,
    model_name="distilbert",
    split="validation",
    seed=SEED
)


if len(predictions_df) != 699:
    raise ValueError(
        f"Expected exactly 699 validation rows, "
        f"got {len(predictions_df)}."
    )


predictions_path = (
    RUN_DIR
    /
    "predictions_validation.csv"
)


predictions_df.to_csv(
    predictions_path,
    index=False
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = get_confusion_matrix(
    all_labels,
    all_predictions
)


confusion_matrix_path = (
    RUN_DIR
    /
    "confusion_matrix_validation.png"
)


save_confusion_matrix_png(
    cm,
    confusion_matrix_path,
    (
        "DistilBERT Validation "
        f"— {args.run_id}"
    )
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(
    "\n"
    +
    "=" * 60
)

print(
    "VALIDATION RESULTS"
)

print(
    "=" * 60
)


print(
    "Run ID:",
    args.run_id
)


print(
    "Encoder mode:",
    encoder_mode
)


print(
    "Seed:",
    SEED
)


print(
    "Validation loss:",
    f"{validation_loss:.4f}"
)


print(
    "Macro-F1:",
    f"{metrics['macro_f1']:.4f}"
)


print(
    "Accuracy:",
    f"{metrics['accuracy']:.4f}"
)


print(
    "\nClass 0 — Not Sarcastic"
)


print(
    "Precision:",
    f"{metrics['precision_0']:.4f}"
)


print(
    "Recall:",
    f"{metrics['recall_0']:.4f}"
)


print(
    "F1:",
    f"{metrics['f1_0']:.4f}"
)


print(
    "\nClass 1 — Sarcastic"
)


print(
    "Precision:",
    f"{metrics['precision_1']:.4f}"
)


print(
    "Recall:",
    f"{metrics['recall_1']:.4f}"
)


print(
    "F1:",
    f"{metrics['f1_1']:.4f}"
)


print(
    "\nPrediction rows:",
    len(predictions_df)
)


print(
    "Metrics saved to:",
    RUN_DIR
    /
    "metrics_validation.json"
)


print(
    "Predictions saved to:",
    predictions_path
)


print(
    "Confusion matrix saved to:",
    confusion_matrix_path
)