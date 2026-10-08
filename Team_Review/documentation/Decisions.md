# Decisions

Important team decisions (README 9.5). Newest at the bottom. Add the date, who decided, and why.
Each group appends its own entries; shared ones affect everyone.

## 2026-10-01 · image group (Yuxiang)

| # | decision | why | affects |
|---|---|---|---|
| D1 | Environment: Python 3.12, torch 2.11.0 (cu128), transformers 5.18.0; one shared `requirements-lock.txt` with macOS markers for torch/torchvision | one tested environment for all groups; Python 3.8 cannot install torch >= 2.7 needed for RTX 50xx GPUs | all |
| D2 | `requirements-lock.txt` saved as UTF-8 with `--extra-index-url .../whl/cu128` on line 1 | PowerShell `>` writes UTF-16 (shows as binary on GitHub); `+cu128` wheels are not on PyPI | all |
| D3 | CLIP revision `3d74acf` (short hash) is used as given | it resolves and loads with transformers 5.18 | image, multimodal |
| D4 | `ImageFile.LOAD_TRUNCATED_IMAGES = True` in the shared loader | `train_004578.png` is truncated but readable (800x800); README forbids dropping samples | all |
| D5 | Every image goes through `load_image()`: palette (P) -> RGBA -> RGB, everything else -> RGB | dataset mixes RGB, P, RGBA, L, CMYK and GIF; CLIP needs RGB | image, multimodal |
| D6 | Empty or blank `text_input` is replaced with `[NO_TEXT]` in the shared loader | README 3.4; 1 train row and 3 test rows are empty | text, multimodal |
| D7 | Image feature = CLIP `pooler_output` (768-d, after post-LayerNorm), not the 512-d projected `image_embeds` | pre-projection feature for a linear probe; **to confirm with the multimodal group** | image, multimodal |
| D8 | Frozen-encoder features are computed once and cached in `features/` (git-ignored) | the encoder never changes, so recomputing it every epoch is wasted time | image (multimodal may reuse) |
| D9 | Class weights `w_c = N / (2 n_c)` from train only: w0 = 2.281, w1 = 0.640 | README 5.2 | all |
| D10 | Model selection: best validation Macro-F1 over all epochs, threshold fixed at 0.5 | README 5.1 | all |
| D11 | Reproduction passes if validation Macro-F1 differs by <= 0.01 | CPU / CUDA / MPS give ~1e-4 feature differences, so exact equality is not expected | all |
| D12 | Shared metric code in `src/common/metrics.py`; format check in `scripts/verify_predictions.py` | one implementation for the three groups (README 9.5) | all |
| D13 | Multimodal baseline uses normalized DistilBERT first-token feature (768-d) and the image group's normalized CLIP `pooler_output` (768-d), concatenated to 1536-d before a `1536 -> 512 -> 2` MLP | matches the fixed README model revisions, preserves both modality representations, and confirms the image/multimodal interface | image, multimodal |
| D14 | New run IDs and extraction destinations are required; full caches are validated against dataset IDs, labels and encoder metadata | Prevent result overwrites and partial-cache training | image |
| D15 | Reproduction outside the 0.01 Macro-F1 tolerance exits nonzero; checkpoint reload checks exact predictions | Automated workflows must propagate comparison failures | image |
| D16 | Prediction CSV probabilities retain inference precision; pandas readers use round-trip parsing | Preserve agreement with the fixed 0.5 threshold | all |
