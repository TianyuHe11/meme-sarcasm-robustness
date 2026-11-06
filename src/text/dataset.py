import pandas as pd
import torch

from torch.utils.data import Dataset


class MemeTextDataset(Dataset):

    def __init__(self, data, tokenizer, max_length=128):

        if isinstance(data, pd.DataFrame):
            self.data = data.copy()
        else:
            self.data = pd.read_csv(data)

        self.data["text_input"] = (
            self.data["text_input"]
            .fillna("[NO_TEXT]")
            .astype(str)
        )

        self.tokenizer = tokenizer
        self.max_length = max_length


    def __len__(self):

        return len(self.data)


    def __getitem__(self, index):

        row = self.data.iloc[index]

        text = row["text_input"]

        label = int(
            row["sarcasm_binary"]
        )

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids":
                encoding["input_ids"].squeeze(0),

            "attention_mask":
                encoding["attention_mask"].squeeze(0),

            "labels":
                torch.tensor(
                    label,
                    dtype=torch.long
                ),

            "sample_id":
                row["sample_id"]
        }

