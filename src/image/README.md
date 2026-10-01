# Image group: frozen CLIP ViT-B/32 baseline

Image-only sarcasm classifier: every meme goes through the **frozen** CLIP ViT-B/32 image encoder
once (768-d `pooler_output`), then a **linear head (768 -> 2)** is trained with weighted
cross-entropy. The best epoch is chosen by validation Macro-F1.

```
image -> CLIP processor (resize, center-crop 224, normalize)
      -> frozen CLIP ViT-B/32 @ 3d74acf -> 768-d vector   (cached once, src/image/extract_features.py)
      -> linear head 768 -> 2 -> softmax -> P(sarcastic)  (trained, src/image/train.py)
      -> predicted_label = P(sarcastic) >= 0.5
```

## Result (validation, seed 42)

| model | Macro-F1 | Accuracy | F1 class 0 | F1 class 1 | best epoch | train time |
|---|---:|---:|---:|---:|---:|---:|
| majority (always 1) | 0.4349 | 0.7697 | 0.0000 | 0.8698 | - | - |
| CLIP ViT-B/32 frozen + linear | **0.5266** | 0.6252 | 0.3105 | 0.7426 | 7 / 30 | 3.1 s |

Confusion matrix (rows = true 0/1, columns = predicted 0/1): `[[59, 102], [160, 378]]`.
Run id: `20261001_clip_vitb32_seed42`. Test split has **not** been scored (kept for the final evaluation).

## 1. Environment (once)

Python 3.12. From the repo root:

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

```bash
# macOS (Apple Silicon) / Linux
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

`requirements-lock.txt` picks the CUDA 12.8 torch build on Windows/Linux and the plain build on macOS.
If it fails on your machine, install torch for your hardware first, then `pip install -r requirements.txt`.

**macOS notes**

- **Apple Silicon (M1-M4) only.** Every pinned package has a macOS arm64 wheel (checked 2026-10-01).
  Intel Macs cannot run this: the newest PyTorch for Intel macOS is 2.2.2. Use another machine, Colab, or CARC.
- No Python 3.12 yet? `brew install python@3.12`, or the installer from python.org.
- The code picks the device automatically: `cuda` -> `mps` (Apple GPU) -> `cpu`. Nothing to change.
- Expect tiny numeric differences vs the Windows/CUDA run; the reproduction check allows 0.01 Macro-F1.

Check the GPU (optional): `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`

## 2. Data path (every new terminal)

Point `MEMOTION_DATA_DIR` at the unzipped team dataset (the folder that contains `train/ validation/ test/`):

```powershell
$env:MEMOTION_DATA_DIR = "C:\path\to\MMSoc_Memotion_exported"     # Windows
```
```bash
export MEMOTION_DATA_DIR=/path/to/MMSoc_Memotion_exported          # macOS / Linux
```

## 3. Run (exact commands, from the repo root)

| step | command | expected | time (RTX 5090) |
|---|---|---|---|
| check data | `python -m scripts.verify_dataset` | `DATASET OK` | ~1-3 min |
| cache CLIP features | `python -m src.image.extract_features` | 3 files, shapes (5593, 768) (699, 768) (700, 768) | ~30 s |
| train head | `python -m src.image.train --run_id 20261001_clip_vitb32_seed42` | `best epoch 7`, validation Macro-F1 0.5266 | ~3 s |
| check CSV format | `python -m scripts.verify_predictions outputs/image/20261001_clip_vitb32_seed42/predictions_validation.csv` | `PREDICTIONS OK` | seconds |
| re-score checkpoint | `python -m src.image.evaluate --run_id 20261001_clip_vitb32_seed42` | `MATCH` | seconds |
| error analysis | `python -m src.image.error_analysis --run_id 20261001_clip_vitb32_seed42` | 4 contact sheets + `summary.md` in `error_analysis/` | seconds |

The first run downloads CLIP (~605 MB) from Hugging Face. On an Apple Silicon Mac or CPU everything still works,
just slower (feature extraction a few minutes). Commands are identical on Windows and macOS; only the way you set
`MEMOTION_DATA_DIR` differs (section 2).

## 4. Outputs

`outputs/image/<run_id>/` (git-ignored; share via Google Drive):

| file | content |
|---|---|
| `config.json` | every setting, versions, class weights, best epoch, command |
| `metrics_validation.json` | README 6.2 format + `validation_loss`, `best_epoch` |
| `predictions_validation.csv` | README 6.1 format, 699 rows, original order |
| `confusion_matrix_validation.png` | confusion matrix of the best epoch |
| `training_log.csv` | per-epoch train loss, val loss, val Macro-F1, val accuracy |
| `README.md` | result table + reproduce commands for this run |
| `error_analysis/` | written by `error_analysis.py`: four contact sheets, `examples.csv`, `summary.md` with observations |
| `reeval/` | written by `evaluate.py` when re-scoring validation (never overwrites the run) |

Checkpoint: `checkpoints/image/<run_id>/best.pt`. The 8.6 KB baseline head at
`checkpoints/image/20261001_clip_vitb32_seed42/best.pt` is intentionally
versioned in GitHub; larger or future checkpoints remain git-ignored and should
be shared through the team Google Drive.

## 5. Reproduction check (for the second group member)

1. Follow sections 1-3 on your own machine.
2. Pass if your validation Macro-F1 is within **0.01** of 0.5266. Exact equality is not expected
   across different hardware (GPU vs CPU vs Apple MPS give ~1e-4 differences in the features).
3. To check the versioned checkpoint instead of retraining, run the `evaluate`
   command; it reads `checkpoints/image/20261001_clip_vitb32_seed42/best.pt`
   and prints `MATCH` or `DIFFERENT`.
4. Add a line to `docs/experiment_log.md` with your machine and result.

## 6. Files

| file | role |
|---|---|
| `src/image/extract_features.py` | step 4: run frozen CLIP once, save `features/clip_vitb32_pooler/{train,validation,test}.pt` |
| `src/image/model.py` | `ImageHead`: linear 768->2 (or 1-hidden-layer MLP if `head.hidden_dim > 0`) |
| `src/image/train.py` | training loop, best-epoch selection, all README 6 outputs |
| `src/image/error_analysis.py` | step 7: contact sheets of confident right/wrong examples + simple error-rate checks |
| `src/image/evaluate.py` | re-score a checkpoint on validation, or on test (final evaluation only) |
| `configs/image_baseline.json` | all hyperparameters (lr 1e-3, AdamW, wd 1e-4, batch 64, 30 epochs, seed 42) |
| shared: `src/common/*.py`, `scripts/verify_*.py` | data loading, labels, seeding, metrics, format checks (used by all groups) |

## 7. Known issues and open tasks

Known issues

- **Noisy validation curve.** Validation Macro-F1 jumps between 0.43 and 0.53 from epoch to epoch and
  validation loss rises after epoch 2. Picking the single best epoch on such a curve is optimistic;
  the image-only signal for sarcasm is weak. Not tuned further on purpose (no tuning on noise).
- **Center crop.** The official CLIP processor crops to a square, so the top and bottom of tall memes
  (often the caption) are cut off. Error analysis: tall images are not worse (error 0.355 vs 0.372 square), n = 107.
- **Not purely visual.** CLIP can partly read rendered text, so the "image-only" model may use caption
  text printed on the image. Matters when comparing with the text-only model.
- **One truncated image** (`train_004578.png`) is loaded with `ImageFile.LOAD_TRUNCATED_IMAGES = True`.
- **Possible format shortcut (error analysis, step 7).** Confident correct "sarcastic" predictions are mostly
  screenshot/tweet layouts and confident "not sarcastic" ones mostly bold top/bottom-text memes; mistakes follow the
  same split. The model may key on meme format rather than meaning. Details:
  `outputs/image/<run_id>/error_analysis/summary.md` (run `python -m src.image.error_analysis --run_id <run_id>`).
- **Subjective labels.** Several validation memes labelled "not sarcastic" read as ironic; label noise limits all models.
- **Hardware differences.** Features differ by ~1e-4 between CPU and GPU; see the 0.01 tolerance above.
- transformers 5.x no longer reports the resolved commit hash, so `clip_commit_resolved` in
  `features/.../meta.json` is `null`; the requested revision `3d74acf` is recorded instead.

Open tasks before Oct 14

- [x] Version the small image-head checkpoint at `checkpoints/image/20261001_clip_vitb32_seed42/best.pt`
- [ ] Reproduction run by the second group member (section 5)
- [x] Error analysis: inspect confident mistakes and correct cases (step 7) -> `src/image/error_analysis.py`
- [ ] Confirm with the multimodal group: image feature = 768-d `pooler_output` (see `docs/decisions.md`)
- [ ] Push to the team GitHub repository (code only; data, features, checkpoints stay out)

Optional, after the baseline

- [ ] Unfreeze the last CLIP block, compare once (README 7.2)
- [ ] Several seeds / lower learning rate to reduce the epoch-to-epoch noise
- [ ] Measure the center-crop effect (crop vs pad-to-square)
