# mac_seed44_20261103_173912

Image-only baseline: frozen CLIP ViT-B/32 (3d74acf) + linear head, seed 44.

## Reproduce

```
# Set MEMOTION_DATA_DIR and choose unused run/cache names.
python -m src.image.extract_features --config "configs/mac_20261103_173912/seed44.json" --splits train validation --out_dir "features/mac_seed44_20261103_173912_reproduction"
python -m src.image.train --config "configs/mac_20261103_173912/seed44.json" --features_dir "features/mac_seed44_20261103_173912_reproduction" --run_id mac_seed44_20261103_173912_reproduction
python -m scripts.verify_predictions outputs/image/mac_seed44_20261103_173912_reproduction/predictions_validation.csv
```

## Validation (best epoch by Macro-F1)

| model | Macro-F1 | Accuracy | F1 class 0 | F1 class 1 | best epoch | train time |
|---|---:|---:|---:|---:|---:|---:|
| majority (always 1) | 0.4349 | 0.7697 | 0.0000 | 0.8698 | - | - |
| clip_vitb32_frozen | 0.5328 | 0.6295 | 0.3202 | 0.7453 | 30 | 2.6s |

Confusion matrix (rows true 0/1, cols predicted 0/1): [[61, 100], [159, 379]]

Checkpoint (not in git): `checkpoints/image/mac_seed44_20261103_173912/best.pt`
