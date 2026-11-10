# Experiment log

Every formal experiment (README 9.5). One row per run; newest at the bottom.

| date | run_id | group | model / change | seed | val Macro-F1 | val Acc | machine | who | notes |
|---|---|---|---|---:|---:|---:|---|---|---|
| 2026-10-01 | 20261001_clip_vitb32_seed42 | image | frozen CLIP ViT-B/32 + linear head, lr 1e-3, 30 epochs, best epoch 7 | 42 | 0.5266 | 0.6252 | Windows, RTX 5090, torch 2.11 cu128 | Yuxiang | majority baseline 0.4349; val curve noisy (0.43-0.53) |
| 2026-10-05 | mac_test | image | Mac reproduction of 20261001_clip_vitb32_seed42 (same config, features re-extracted on MPS) | 42 | 0.5266 | 0.6252 | MacBook Pro, Apple Silicon, MPS, torch 2.11 | Yuxiang | identical to Windows run: best epoch 7, same confusion matrix |
| 2026-11-03 | mac_seed42_20261103_173602 | image | formal seed 42: frozen CLIP ViT-B/32 + linear head, `configs/image_baseline.json`, MPS feature cache of 2026-10-05, best epoch 7 | 42 | 0.5266 | 0.6252 | MacBook Pro, Apple Silicon, MPS, torch 2.11 | Yuxiang | retrained here so the three seeds share one environment; Windows reference `20261006_code_fixes_validation_v2` is 0.5276 |
| 2026-11-03 | mac_seed43_20261103_173912 | image | formal seed 43: same settings, only the seed changed, best epoch 9 | 43 | 0.5302 | 0.5923 | MacBook Pro, Apple Silicon, MPS, torch 2.11 | Yuxiang | class-0 recall 0.497, against 0.366 and 0.379 for seeds 42 and 44 |
| 2026-11-03 | mac_seed44_20261103_173912 | image | formal seed 44: same settings, only the seed changed, best epoch 30 | 44 | 0.5328 | 0.6295 | MacBook Pro, Apple Silicon, MPS, torch 2.11 | Yuxiang | three-seed mean 0.5299, sample SD 0.0031 |
| 2026-11-03 | 20261103_175607_053196_full_validation | image | visual robustness evaluation of the three heads above: clean, blur σ 1/2/4, occlusion 10/25/40%, gray; protocol `visual_v1_proposed`; no training | 42, 43, 44 | 0.5299 (clean mean) | 0.6156 (clean mean) | MacBook Pro, Apple Silicon, MPS, torch 2.11 | Yuxiang | validation only; protocol not yet confirmed by both groups; see docs/Image_Visual_Robustness.md |
