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

## 2026-11-03 · image group (Yuxiang)

| # | decision | why | affects |
|---|---|---|---|
| D14 | The formal image baseline is three heads, seeds 42, 43 and 44, trained on one Mac (MPS) from one feature cache: `mac_seed42_20261103_173602`, `mac_seed43_20261103_173912`, `mac_seed44_20261103_173912`. The Windows seed-42 run `20261006_code_fixes_validation_v2` stays as the historical reference | the roadmap asks for three independent seeds, and new clean and perturbed runs must share encoder revision, precision and preprocessing; the Mac seed-42 head is within 0.001 Macro-F1 of the reference | image, multimodal |
| D15 | Visual protocol `visual_v1_proposed`: perturb the 224x224 CLIP input after resize and center crop and before normalization; Gaussian blur sigma 1, 2, 4; gray-block occlusion of 10%, 25%, 40% of the input placed by SHA256(perturbation seed, sample ID); perturbation seed 2026 | one deterministic definition shared by the image and multimodal models; **proposed, to be confirmed by both groups** | image, multimodal |
| D16 | A missing image is represented by a uniform RGB(128,128,128) input that still passes through CLIP, never by a zero feature vector | roadmap week 1; the two interventions are different and must not be mixed | image, multimodal |
| D17 | Image robustness results report a bootstrap interval over validation samples, AUROC and the number of class-0 predictions next to Macro-F1 at the fixed 0.5 threshold (added 2026-11-09) | the seed standard deviation understates uncertainty, clean checkpoints are selected on validation (D10), and several measured drops are shifts of the decision boundary | image; proposed for all groups |
