# Experiment log

Every formal experiment (README 9.5). One row per run; newest at the bottom.

| date | run_id | group | model / change | seed | val Macro-F1 | val Acc | machine | who | notes |
|---|---|---|---|---:|---:|---:|---|---|---|
| 2026-10-01 | 20261001_clip_vitb32_seed42 | image | frozen CLIP ViT-B/32 + linear head, lr 1e-3, 30 epochs, best epoch 7 | 42 | 0.5266 | 0.6252 | Windows, RTX 5090, torch 2.11 cu128 | Yuxiang | majority baseline 0.4349; val curve noisy (0.43-0.53) |
| 2026-10-05 | mac_test | image | Mac reproduction of 20261001_clip_vitb32_seed42 (same config, features re-extracted on MPS) | 42 | 0.5266 | 0.6252 | MacBook Pro, Apple Silicon, MPS, torch 2.11 | Yuxiang | identical to Windows run: best epoch 7, same confusion matrix |
| 2026-10-01 | 20261001_clip_vitb32_seed42_zhihan_rtx3080 | image | Independent frozen CLIP + linear-head reproduction; 30 epochs, best epoch 7 | 42 | 0.527606 | 0.626609 | Windows, RTX 3080, torch 2.11.0+cu128 | Zhihan Zhu | Difference from original Macro-F1: 0.001027; checkpoint reload verified; Test not scored |
| 2026-10-06 | 20261006_code_fixes_validation_v2 | image | Full run after four code fixes; fresh Train/Validation features; 30 epochs, best epoch 7 | 42 | 0.527606 | 0.626609 | Windows, RTX 3080, torch 2.11.0+cu128 | Zhihan Zhu | 11-step reproduction passed; 699 predictions byte-identical after reload; Test not scored |
