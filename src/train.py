import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import MemeTextDataset
from model import DistilBertSarcasmClassifier

TRAIN_PATH = "data/MMSoc_Memotion_exported/train/metadata.csv"

VALIDATION_PATH = (
    "data/MMSoc_Memotion_exported/validation/metadata.csv"
)

CONFIG_PATH = "configs/text_baseline.json"

OUTPUT_DIR = Path(
    "outputs/text/20261008_distilbert_frozen_seed42"
)


with open(CONFIG_PATH, "r") as file:
    config = json.load(file)


SEED = config["seed"]
BATCH_SIZE = config["batch_size"]
LEARNING_RATE = config["learning_rate"]
EPOCHS = config["epochs"]
MAX_LENGTH = config["max_length"]
WEIGHT_DECAY = config["weight_decay"]
THRESHOLD = config["threshold"]

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


with open(
    OUTPUT_DIR / "config.json",
    "w"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if torch.cuda.is_available():

    device = torch.device("cuda")

elif torch.backends.mps.is_available():

    device = torch.device("mps")

else:

    device = torch.device("cpu")


print(
    "Using device:",
    device
)

tokenizer = AutoTokenizer.from_pretrained(
    config["model_id"],
    revision=config["revision"]
)

train_dataset = MemeTextDataset(
    TRAIN_PATH,
    tokenizer,
    max_length=MAX_LENGTH
)


validation_dataset = MemeTextDataset(
    VALIDATION_PATH,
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

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

train_df = pd.read_csv(
    TRAIN_PATH
)


label_counts = (
    train_df["sarcasm_binary"]
    .value_counts()
    .sort_index()
)


class_0_count = label_counts[0]

class_1_count = label_counts[1]


total_count = (
    class_0_count +
    class_1_count
)


class_0_weight = (
    total_count /
    (2 * class_0_count)
)


class_1_weight = (
    total_count /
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
                loss.item() *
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
                probability_1 >= threshold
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
        total_loss /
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

best_macro_f1 = -1.0

training_log = []

training_start_time = time.time()


for epoch in range(
    1,
    EPOCHS + 1
):

    print(
        "\n" +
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
            loss.item() *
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
        total_train_loss /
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


        checkpoint_path = (
            OUTPUT_DIR /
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

training_end_time = time.time()


training_seconds = (
    training_end_time -
    training_start_time
)


print(
    "\n" +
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
    "Training seconds:",
    f"{training_seconds:.2f}"
)

training_log_df = pd.DataFrame(
    training_log
)


training_log_df.to_csv(
    OUTPUT_DIR /
    "training_log.csv",

    index=False
)

training_info = {
    "training_seconds":
        training_seconds,

    "best_validation_macro_f1":
        best_macro_f1
}


with open(
    OUTPUT_DIR /
    "training_info.json",

    "w"
) as file:

    json.dump(
        training_info,
        file,
        indent=4
    )