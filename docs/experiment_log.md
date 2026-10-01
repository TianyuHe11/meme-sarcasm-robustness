# Experiment log

Every formal experiment (README 9.5). One row per run; newest at the bottom.

| date | run_id | group | model / change | seed | val Macro-F1 | val Acc | machine | who | notes |
|---|---|---|---|---:|---:|---:|---|---|---|
| 2026-10-01 | 20261001_clip_vitb32_seed42 | image | frozen CLIP ViT-B/32 + linear head, lr 1e-3, 30 epochs, best epoch 7 | 42 | 0.5266 | 0.6252 | Windows, RTX 5090, torch 2.11 cu128 | Yuxiang | majority baseline 0.4349; val curve noisy (0.43-0.53) |
