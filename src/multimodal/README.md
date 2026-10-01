# Multimodal baseline: frozen DistilBERT + frozen CLIP

The initial multimodal model follows the shared project specification:

```text
text_input -> frozen DistilBERT first-token feature (768)
                                                    \
                                                     normalize + concatenate (1536)
                                                    /                         |
image -> frozen CLIP vision pooler_output (768)                               v
                                                               MLP 1536 -> 512 -> 2
```

Only the fusion MLP is trainable. The two pretrained encoders stay frozen and
in evaluation mode. The image representation is the same CLIP ViT-B/32
`pooler_output` used by the image group; the image-only `768 -> 2` head is not
used because multimodal fusion needs the full 768-dimensional representation.

## Fixed model versions

- Text: `distilbert/distilbert-base-uncased`
  at `1c4513b2eedbda136f57676a34eea67aba266e5c`
- Image: `openai/clip-vit-base-patch32` at `3d74acf`
- Maximum text length: 128 tokens
- Random seed: 42

## Smoke test

From the repository root with the virtual environment activated and
`MEMOTION_DATA_DIR` set:

```powershell
python -m src.multimodal.smoke_test --batch_size 2
```

The test reads real validation samples and must report:

```text
text_features: (2, 768)
image_features: (2, 768)
fused_features: (2, 1536)
logits: (2, 2)
MULTIMODAL SMOKE TEST OK
```

This test does not train the model or write to the dataset.
