import torch.nn as nn

from transformers import AutoModel


MODEL_ID = "distilbert/distilbert-base-uncased"

REVISION = "1c4513b2eedbda136f57676a34eea67aba266e5c"


class DistilBertSarcasmClassifier(nn.Module):

    def __init__(self, freeze_encoder=True):
        super().__init__()

        self.distilbert = AutoModel.from_pretrained(
            MODEL_ID,
            revision=REVISION
        )

        if freeze_encoder:
            for parameter in self.distilbert.parameters():
                parameter.requires_grad = False

        self.dropout = nn.Dropout(0.2)

        self.classifier = nn.Linear(
            self.distilbert.config.hidden_size,
            2
        )


    def forward(
        self,
        input_ids,
        attention_mask
    ):

        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_state = outputs.last_hidden_state

        cls_embedding = hidden_state[:, 0]

        cls_embedding = self.dropout(
            cls_embedding
        )

        logits = self.classifier(
            cls_embedding
        )

        return logits