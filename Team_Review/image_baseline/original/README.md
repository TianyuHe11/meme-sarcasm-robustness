> **Documentation note, October 7:** This is the result record for the named experiment. Its archived commands are not the recipient setup instructions. Use the [current reproduction guide](../../../README.md) for runnable commands.

# 20261001_clip_vitb32_seed42

Image-only baseline: frozen CLIP ViT-B/32 (3d74acf) + linear head, seed 42.

## Reproduce

```
python -m src.image.extract_features
python -m src.image.train 
python -m scripts.verify_predictions outputs/image/20261001_clip_vitb32_seed42/predictions_validation.csv
```

## Validation (best epoch by Macro-F1)

| model | Macro-F1 | Accuracy | F1 class 0 | F1 class 1 | best epoch | train time |
|---|---:|---:|---:|---:|---:|---:|
| majority (always 1) | 0.4349 | 0.7697 | 0.0000 | 0.8698 | - | - |
| clip_vitb32_frozen | 0.5266 | 0.6252 | 0.3105 | 0.7426 | 7 | 3.1s |

Confusion matrix (rows true 0/1, cols predicted 0/1): [[59, 102], [160, 378]]

Checkpoint (not in git): `checkpoints\image\20261001_clip_vitb32_seed42\best.pt`
