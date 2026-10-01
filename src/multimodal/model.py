"""Frozen DistilBERT + frozen CLIP vision encoder with a small fusion MLP."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, CLIPModel


class MultimodalClassifier(nn.Module):
    """Fuse 768-d text and 768-d image features into binary logits.

    The pretrained encoders are frozen and kept in evaluation mode. Only the
    fusion/classification MLP is trainable.
    """

    def __init__(
        self,
        text_model_id: str,
        text_revision: str,
        clip_model_id: str,
        clip_revision: str,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        num_classes: int = 2,
        normalize_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(
            text_model_id, revision=text_revision
        )
        self.clip = CLIPModel.from_pretrained(
            clip_model_id, revision=clip_revision
        )
        self.normalize_embeddings = normalize_embeddings

        for encoder in (self.text_encoder, self.clip):
            encoder.requires_grad_(False)
            encoder.eval()

        text_dim = int(self.text_encoder.config.dim)
        image_dim = int(self.clip.config.vision_config.hidden_size)
        fusion_dim = text_dim + image_dim
        if text_dim != 768 or image_dim != 768 or fusion_dim != 1536:
            raise ValueError(
                f"Unexpected feature dimensions: text={text_dim}, "
                f"image={image_dim}, fusion={fusion_dim}"
            )

        self.text_dim = text_dim
        self.image_dim = image_dim
        self.fusion_dim = fusion_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def train(self, mode: bool = True) -> "MultimodalClassifier":
        """Train the fusion head while frozen encoders stay deterministic."""
        super().train(mode)
        self.text_encoder.eval()
        self.clip.eval()
        return self

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            output = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            features = output.last_hidden_state[:, 0, :]
        if self.normalize_embeddings:
            features = F.normalize(features, dim=-1)
        return features

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            output = self.clip.vision_model(pixel_values=pixel_values)
            features = output.pooler_output
        if self.normalize_embeddings:
            features = F.normalize(features, dim=-1)
        return features

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        text_features = self.encode_text(input_ids, attention_mask)
        image_features = self.encode_image(pixel_values)
        fused_features = torch.cat((text_features, image_features), dim=-1)
        logits = self.classifier(fused_features)

        if return_features:
            return {
                "text_features": text_features,
                "image_features": image_features,
                "fused_features": fused_features,
                "logits": logits,
            }
        return logits


def build_model(config: dict) -> MultimodalClassifier:
    """Construct the baseline directly from configs/multimodal_baseline.json."""
    fusion = config["fusion"]
    return MultimodalClassifier(
        text_model_id=config["text_model_id"],
        text_revision=config["text_revision"],
        clip_model_id=config["clip_model_id"],
        clip_revision=config["clip_revision"],
        hidden_dim=fusion["hidden_dim"],
        dropout=fusion["dropout"],
        num_classes=fusion["num_classes"],
        normalize_embeddings=config["normalize_embeddings"],
    )
