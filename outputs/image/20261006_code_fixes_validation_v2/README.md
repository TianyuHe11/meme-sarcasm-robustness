> **Documentation note, October 7:** This is the result record for the named experiment. Its archived commands are not the recipient setup instructions. Use the [current reproduction guide](../../../README.md) for runnable commands.

# 20261006_code_fixes_validation_v2

Image-only baseline: frozen CLIP ViT-B/32 (3d74acf) + linear head, seed 42.

## Reproduce

```
# Set MEMOTION_DATA_DIR and choose unused run/cache names.
python -m src.image.extract_features --config "configs/image_baseline.json" --splits train validation --out_dir "features/20261006_code_fixes_validation_v2_reproduction"
python -m src.image.train --config "configs/image_baseline.json" --features_dir "features/20261006_code_fixes_validation_v2_reproduction" --run_id 20261006_code_fixes_validation_v2_reproduction
python -m scripts.verify_predictions outputs/image/20261006_code_fixes_validation_v2_reproduction/predictions_validation.csv
```

## Validation (best epoch by Macro-F1)

| model | Macro-F1 | Accuracy | F1 class 0 | F1 class 1 | best epoch | train time |
|---|---:|---:|---:|---:|---:|---:|
| majority (always 1) | 0.4349 | 0.7697 | 0.0000 | 0.8698 | - | - |
| clip_vitb32_frozen | 0.5276 | 0.6266 | 0.3113 | 0.7439 | 7 | 2.7s |

Confusion matrix (rows true 0/1, cols predicted 0/1): [[59, 102], [159, 379]]

Checkpoint (not in git): `checkpoints\image\20261006_code_fixes_validation_v2\best.pt`
