import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay
)

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import MemeTextDataset
from model import DistilBertSarcasmClassifier


VALIDATION_PATH = (
    "data/MMSoc_Memotion_exported/validation/metadata.csv"
)

TRAIN_PATH = (
    "data/MMSoc_Memotion_exported/train/metadata.csv"
)

RUN_DIR = Path(
    "outputs/text/20261008_distilbert_frozen_seed42"
)

CONFIG_PATH = RUN_DIR / "config.json"
CHECKPOINT_PATH = RUN_DIR / "best_model.pt"
TRAINING_INFO_PATH = RUN_DIR / "training_info.json"
OUTPUT_DIR = RUN_DIR


with open(CONFIG_PATH, "r") as file:
    config = json.load(file)


SEED = config["seed"]
BATCH_SIZE = config["batch_size"]
MAX_LENGTH = config["max_length"]
THRESHOLD = config["threshold"]


if torch.cuda.is_available():

    device = torch.device("cuda")

elif torch.backends.mps.is_available():

    device = torch.device("mps")

else:

    device = torch.device("cpu")


print("Using device:", device)


tokenizer = AutoTokenizer.from_pretrained(
    config["model_id"],
    revision=config["revision"]
)


validation_dataset = MemeTextDataset(
    VALIDATION_PATH,
    tokenizer,
    max_length=MAX_LENGTH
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


criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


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
            loss.item() *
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


validation_loss = (
    total_loss /
    total_samples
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


precision_0 = precision_score(
    all_labels,
    all_predictions,
    pos_label=0,
    zero_division=0
)


recall_0 = recall_score(
    all_labels,
    all_predictions,
    pos_label=0,
    zero_division=0
)


f1_0 = f1_score(
    all_labels,
    all_predictions,
    pos_label=0,
    zero_division=0
)


precision_1 = precision_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)


recall_1 = recall_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)


f1_1 = f1_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0
)


with open(
    TRAINING_INFO_PATH,
    "r"
) as file:

    training_info = json.load(file)


training_seconds = (
    training_info[
        "training_seconds"
    ]
)


metrics = {
    "model_name":
        "distilbert",

    "split":
        "validation",

    "seed":
        SEED,

    "threshold":
        THRESHOLD,

    "macro_f1":
        macro_f1,

    "accuracy":
        accuracy,

    "precision_0":
        precision_0,

    "recall_0":
        recall_0,

    "f1_0":
        f1_0,

    "precision_1":
        precision_1,

    "recall_1":
        recall_1,

    "f1_1":
        f1_1,

    "validation_loss":
        validation_loss,

    "training_seconds":
        training_seconds
}


with open(
    OUTPUT_DIR /
    "metrics_validation.json",

    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


predictions_df = pd.DataFrame(
    {
        "sample_id":
            all_sample_ids,

        "true_label":
            all_labels,

        "predicted_label":
            all_predictions,

        "probability_1":
            all_probabilities,

        "model_name":
            "distilbert",

        "split":
            "validation",

        "seed":
            SEED
    }
)


predictions_df.to_csv(
    OUTPUT_DIR /
    "predictions_validation.csv",

    index=False
)


cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Not Sarcastic",
        "Sarcastic"
    ]
)


display.plot()

plt.title(
    "DistilBERT Validation Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "confusion_matrix_validation.png",
    dpi=200
)

plt.close()


print("\n" + "=" * 60)

print("VALIDATION RESULTS")

print("=" * 60)


print(
    "Validation loss:",
    f"{validation_loss:.4f}"
)

print(
    "Macro-F1:",
    f"{macro_f1:.4f}"
)

print(
    "Accuracy:",
    f"{accuracy:.4f}"
)


print("\nClass 0:")

print(
    "Precision:",
    f"{precision_0:.4f}"
)

print(
    "Recall:",
    f"{recall_0:.4f}"
)

print(
    "F1:",
    f"{f1_0:.4f}"
)


print("\nClass 1:")

print(
    "Precision:",
    f"{precision_1:.4f}"
)

print(
    "Recall:",
    f"{recall_1:.4f}"
)

print(
    "F1:",
    f"{f1_1:.4f}"
)


print(
    "\nPrediction rows:",
    len(predictions_df)
)