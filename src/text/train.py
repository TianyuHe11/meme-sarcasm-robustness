import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.common.data import load_split
from src.common.reproducibility import get_device, set_seed
from src.text.dataset import MemeTextDataset
from src.text.model import DistilBertSarcasmClassifier


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Train DistilBERT text-only sarcasm classifier."
)

parser.add_argument(
    "--config",
    default="configs/text_baseline.json",
    help="Path to the text model config JSON."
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
    "--run_id",
    required=True,
    help="Unique run name under outputs/text/."
)

parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="Optional seed override."
)

parser.add_argument(
    "--overwrite",
    action="store_true",
    help="Allow writing into an existing non-empty run directory."
)

args = parser.parse_args()


# ============================================================
# CONFIG
# ============================================================

CONFIG_PATH = args.config

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

if args.seed is not None:
    config["seed"] = args.seed


SEED = config["seed"]
BATCH_SIZE = config["batch_size"]
LEARNING_RATE = config["learning_rate"]
EPOCHS = config["epochs"]
MAX_LENGTH = config["max_length"]
WEIGHT_DECAY = config["weight_decay"]
THRESHOLD = config["threshold"]


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    Path("outputs")
    / "text"
    / args.run_id
)

if (
    OUTPUT_DIR.exists()
    and any(OUTPUT_DIR.iterdir())
    and not args.overwrite
):
    raise RuntimeError(
        f"{OUTPUT_DIR} already contains files. "
        "Use a new --run_id or explicitly pass --overwrite."
    )

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Save the resolved configuration used for this run.
resolved_config = dict(config)

resolved_config["run_id"] = args.run_id
resolved_config["data_source"] = (
    args.data_dir
    if args.data_dir is not None
    else "MEMOTION_DATA_DIR"
)

resolved_config["encoder_mode"] = (
    "frozen"
    if config["freeze_encoder"]
    else "fine_tuned"
)

with open(
    OUTPUT_DIR / "config.json",
    "w"
) as file:

    json.dump(
        resolved_config,
        file,
        indent=4
    )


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
    "Encoder mode:",
    resolved_config["encoder_mode"]
)

print(
    "Seed:",
    SEED
)


# ============================================================
# TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    config["model_id"],
    revision=config["revision"]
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


train_dataset = MemeTextDataset(
    train_df,
    tokenizer,
    max_length=MAX_LENGTH
)


validation_dataset = MemeTextDataset(
    validation_df,
    tokenizer,
    max_length=MAX_LENGTH
)


print(
    "Training samples:",
    len(train_dataset)
)

print(
    "Validation samples:",
    len(validation_dataset)
)


# ============================================================
# DATA LOADERS
# ============================================================

train_generator = torch.Generator()

train_generator.manual_seed(
    SEED
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=train_generator
)


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

label_counts = (
    train_df["sarcasm_binary"]
    .value_counts()
    .sort_index()
)


class_0_count = label_counts[0]

class_1_count = label_counts[1]


total_count = (
    class_0_count
    +
    class_1_count
)


class_0_weight = (
    total_count
    /
    (2 * class_0_count)
)


class_1_weight = (
    total_count
    /
    (2 * class_1_count)
)


class_weights = torch.tensor(
    [
        class_0_weight,
        class_1_weight
    ],
    dtype=torch.float32
).to(device)


print(
    "Class 0 count:",
    class_0_count
)

print(
    "Class 1 count:",
    class_1_count
)

print(
    "Class weights:",
    class_weights
)


# ============================================================
# MODEL
# ============================================================

model = DistilBertSarcasmClassifier(
    freeze_encoder=config["freeze_encoder"]
)


model = model.to(device)


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


trainable_parameters = filter(
    lambda parameter:
        parameter.requires_grad,
    model.parameters()
)


optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def evaluate(
    model,
    data_loader,
    criterion,
    device,
    threshold
):

    model.eval()

    total_loss = 0.0

    all_labels = []

    all_predictions = []

    all_probabilities = []

    all_sample_ids = []


    with torch.no_grad():

        for batch in data_loader:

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


            total_loss += (
                loss.item()
                *
                labels.size(0)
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
                threshold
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


    average_loss = (
        total_loss
        /
        len(data_loader.dataset)
    )


    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro"
    )


    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )


    return {
        "validation_loss":
            average_loss,

        "macro_f1":
            macro_f1,

        "accuracy":
            accuracy,

        "labels":
            all_labels,

        "predictions":
            all_predictions,

        "probabilities":
            all_probabilities,

        "sample_ids":
            all_sample_ids
    }


# ============================================================
# TRAINING
# ============================================================

best_macro_f1 = -1.0

best_epoch = None

training_log = []

training_start_time = time.time()


for epoch in range(
    1,
    EPOCHS + 1
):

    print(
        "\n"
        +
        "=" * 60
    )

    print(
        f"Epoch {epoch}/{EPOCHS}"
    )

    print(
        "=" * 60
    )


    model.train()


    total_train_loss = 0.0

    total_train_samples = 0


    for batch_number, batch in enumerate(
        train_loader,
        start=1
    ):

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


        optimizer.zero_grad()


        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )


        loss = criterion(
            logits,
            labels
        )


        loss.backward()


        optimizer.step()


        batch_size = labels.size(0)


        total_train_loss += (
            loss.item()
            *
            batch_size
        )


        total_train_samples += (
            batch_size
        )


        if batch_number % 50 == 0:

            print(
                f"Batch "
                f"{batch_number}/"
                f"{len(train_loader)}"
            )


    average_train_loss = (
        total_train_loss
        /
        total_train_samples
    )


    validation_results = evaluate(
        model,
        validation_loader,
        criterion,
        device,
        THRESHOLD
    )


    validation_loss = (
        validation_results[
            "validation_loss"
        ]
    )


    macro_f1 = (
        validation_results[
            "macro_f1"
        ]
    )


    accuracy = (
        validation_results[
            "accuracy"
        ]
    )


    print(
        f"\nTraining loss: "
        f"{average_train_loss:.4f}"
    )


    print(
        f"Validation loss: "
        f"{validation_loss:.4f}"
    )


    print(
        f"Validation Macro-F1: "
        f"{macro_f1:.4f}"
    )


    print(
        f"Validation accuracy: "
        f"{accuracy:.4f}"
    )


    training_log.append(
        {
            "epoch":
                epoch,

            "training_loss":
                average_train_loss,

            "validation_loss":
                validation_loss,

            "validation_macro_f1":
                macro_f1,

            "validation_accuracy":
                accuracy
        }
    )


    if macro_f1 > best_macro_f1:

        best_macro_f1 = (
            macro_f1
        )

        best_epoch = epoch


        checkpoint_path = (
            OUTPUT_DIR
            /
            "best_model.pt"
        )


        torch.save(
            model.state_dict(),
            checkpoint_path
        )


        print(
            "Saved new best model"
        )


        print(
            "Best Macro-F1:",
            f"{best_macro_f1:.4f}"
        )


# ============================================================
# TRAINING COMPLETE
# ============================================================

training_end_time = time.time()


training_seconds = (
    training_end_time
    -
    training_start_time
)


print(
    "\n"
    +
    "=" * 60
)

print(
    "TRAINING COMPLETE"
)

print(
    "=" * 60
)


print(
    "Best validation Macro-F1:",
    f"{best_macro_f1:.4f}"
)


print(
    "Best epoch:",
    best_epoch
)


print(
    "Training seconds:",
    f"{training_seconds:.2f}"
)


# ============================================================
# SAVE TRAINING LOG
# ============================================================

training_log_df = pd.DataFrame(
    training_log
)


training_log_df.to_csv(
    OUTPUT_DIR
    /
    "training_log.csv",

    index=False
)


# ============================================================
# SAVE TRAINING INFO
# ============================================================

training_info = {
    "run_id":
        args.run_id,

    "seed":
        SEED,

    "encoder_mode":
        resolved_config[
            "encoder_mode"
        ],

    "freeze_encoder":
        config[
            "freeze_encoder"
        ],

    "model_id":
        config[
            "model_id"
        ],

    "model_revision":
        config[
            "revision"
        ],

    "best_epoch":
        best_epoch,

    "training_seconds":
        training_seconds,

    "best_validation_macro_f1":
        best_macro_f1
}


with open(
    OUTPUT_DIR
    /
    "training_info.json",

    "w"
) as file:

    json.dump(
        training_info,
        file,
        indent=4
    )