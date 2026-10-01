# Meme Sarcasm Robustness

Reproducible baselines for binary meme sarcasm detection in CSCI 566:

- text: DistilBERT
- image: CLIP ViT-B/32
- multimodal: frozen DistilBERT + frozen CLIP features + a small fusion MLP

The dataset, downloaded model files, cached features, virtual environments,
experiment outputs, and all non-allow-listed checkpoints are deliberately
excluded from GitHub.

## Current status

- Shared dataset validation: complete
- Image-only frozen CLIP baseline: complete
- Multimodal frozen-encoder model and real-data forward smoke test: complete
- Full multimodal feature caching/training/evaluation: not yet implemented

## Fixed interfaces

| Item | Value |
|---|---|
| Python | 3.12 |
| PyTorch | 2.11.0 |
| torchvision | 0.26.0 |
| Transformers | 5.18.0 |
| Text model | `distilbert/distilbert-base-uncased` |
| Text revision | `1c4513b2eedbda136f57676a34eea67aba266e5c` |
| Text feature | first token of `last_hidden_state`, 768-d |
| Image model | `openai/clip-vit-base-patch32` |
| Image revision | `3d74acf` |
| Image feature | vision `pooler_output`, 768-d |
| Multimodal feature | normalized concatenation, 1536-d |
| Seed | 42 |
| Primary metric | validation Macro-F1 |

## Clone and create the environment

Windows PowerShell:

```powershell
git clone <TEAM_REPOSITORY_URL>
cd meme-sarcasm-robustness
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

The lock file reproduces the tested Windows/NVIDIA CUDA 12.8 environment and
contains platform markers for Apple Silicon macOS. If the exact lock is not
compatible with a member's hardware, install the matching PyTorch build first,
then install `requirements.txt`, and record the actual versions used.

Do not install a separate CUDA Toolkit or cuDNN for the PyTorch wheel. An
up-to-date NVIDIA driver is sufficient for the tested Windows setup.

Verify the environment:

```powershell
python -c "import torch, torchvision, transformers; print(torch.__version__); print(torchvision.__version__); print(transformers.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip check
```

## Configure the dataset locally

Each member obtains the team dataset separately and leaves it outside the Git
repository. The dataset root must contain `train/`, `validation/`, and `test/`,
with a `metadata.csv` inside every split.

For the current PowerShell session:

```powershell
$env:MEMOTION_DATA_DIR = "C:\path\to\MMSoc_Memotion_exported"
```

Optionally save it for future terminals:

```powershell
[Environment]::SetEnvironmentVariable(
  "MEMOTION_DATA_DIR",
  "C:\path\to\MMSoc_Memotion_exported",
  "User"
)
```

Validate the local copy without modifying it:

```powershell
python -m scripts.verify_dataset
```

Expected final line:

```text
DATASET OK
```

## Run the image baseline

See [`src/image/README.md`](src/image/README.md) for the image group's exact
feature extraction, training, evaluation, and reproduction commands.

## Run the multimodal smoke test

```powershell
python -m src.multimodal.smoke_test --batch_size 2
```

Expected shapes:

```text
text_features: (2, 768)
image_features: (2, 768)
fused_features: (2, 1536)
logits: (2, 2)
MULTIMODAL SMOKE TEST OK
```

The first run downloads the two fixed public model revisions into the local
Hugging Face cache. Those downloaded files must not be committed.

## Repository contents versus local-only files

Commit:

- `README.md`, `.gitignore`
- `requirements.txt`, `requirements-lock.txt`
- `configs/`
- `src/`
- `scripts/`
- `docs/`
- `outputs/.gitkeep`
- `checkpoints/image/20261001_clip_vitb32_seed42/best.pt` (8.6 KB image-head baseline)

Keep local or share separately through the team's approved storage:

- `.venv/`
- dataset folders and ZIP archives
- `hf_cache/`
- `features/`
- all checkpoints except the explicitly allow-listed 8.6 KB image-head baseline
- generated files under `outputs/`
- API keys, tokens, `.env`, IDE settings, and machine-specific paths

Never commit a large file and delete it in a later commit; it remains in Git
history. Check `git status` before every commit.
