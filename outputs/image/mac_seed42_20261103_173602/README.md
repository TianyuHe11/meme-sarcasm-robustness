# mac_seed42_20261103_173602

Image-only baseline: frozen CLIP ViT-B/32 (3d74acf) + linear head, seed 42.

## Reproduce

```
# Set MEMOTION_DATA_DIR and choose unused run/cache names.
python -m src.image.extract_features --config "configs/image_baseline.json" --splits train validation --out_dir "features/mac_seed42_20261103_173602_reproduction"
python -m src.image.train --config "configs/image_baseline.json" --features_dir "features/mac_seed42_20261103_173602_reproduction" --run_id mac_seed42_20261103_173602_reproduction
python -m scripts.verify_predictions outputs/image/mac_seed42_20261103_173602_reproduction/predictions_validation.csv
```

## Validation (best epoch by Macro-F1)

| model | Macro-F1 | Accuracy | F1 class 0 | F1 class 1 | best epoch | train time |
|---|---:|---:|---:|---:|---:|---:|
| majority (always 1) | 0.4349 | 0.7697 | 0.0000 | 0.8698 | - | - |
| clip_vitb32_frozen | 0.5266 | 0.6252 | 0.3105 | 0.7426 | 7 | 2.7s |

Confusion matrix (rows true 0/1, cols predicted 0/1): [[59, 102], [160, 378]]

Checkpoint (not in git): `checkpoints/image/mac_seed42_20261103_173602/best.pt`
