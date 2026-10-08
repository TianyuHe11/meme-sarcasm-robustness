# Image reproduction in the shared GitHub repository

Run commands from the cloned repository root. See [the image source guide](../src/image/README.md) for the model, settings and dependencies.

## Setup

Use Python 3.12. In a terminal, first change directory to the extracted `meme-sarcasm-robustness/` folder.
The locked environment is the tested Windows/NVIDIA reference. For a different machine, follow
`requirements.txt` to install PyTorch for your hardware, then the remaining dependencies.
Actual execution was verified on Windows with an RTX 3080; CPU/MPS paths were not run in this audit.

Create your own virtual environment and install `requirements-lock.txt`
or `requirements.txt` as described in the image guide. Set `MEMOTION_DATA_DIR` to your
fixed team dataset containing Train, Validation and Test metadata/images. Relative paths
and commands below assume you are inside `meme-sarcasm-robustness/`.

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install -r requirements-lock.txt
$env:MEMOTION_DATA_DIR = 'C:/path/to/team_dataset'
python -m scripts.verify_dataset
python -m unittest discover -s tests -v
```

On macOS/Linux, activate the environment with `source .venv/bin/activate` and set the
environment variable with `export MEMOTION_DATA_DIR=/path/to/team_dataset`.

If PowerShell blocks activation, run the environment's Python directly, for example
`./.venv/Scripts/python.exe -m scripts.verify_dataset`; activation is optional. The existing
dataset path is still required even when reusing cached features: IDs and labels are validated.
Replace `YOUR_NEW_RUN_ID`, `YOUR_NEW_CACHE`, and `YOUR_NEW_REPLAY` with your own unused names.

## Use the companion feature cache (optional)

The companion file is `Image_Features_CLIP_ViTB32_Reviewed_20261007.zip`, shared separately.
Extract it to a temporary location. Inside its `Meme_Sarcasm_Team_Handoff_20261006/meme-sarcasm-robustness/` folder, copy `features/` into the cloned repository root.
The resulting cache must be `features/20261006_code_fixes_validation_v2/{train.pt,validation.pt,meta.json}`.
Do not copy the outer handoff folder into the repository. Check its companion manifest before use.
The dataset path is required even when using cached features. Test features are not supplied.

```powershell
# Re-score an included checkpoint: choose an UNUSED output directory.
python -m src.image.evaluate --run_id 20261006_code_fixes_validation_v2 --features_dir features/20261006_code_fixes_validation_v2 --out_dir outputs/review/YOUR_NEW_REPLAY

# Train a fresh classifier head using the full cache: choose an UNUSED run ID.
python -m src.image.train --features_dir features/20261006_code_fixes_validation_v2 --run_id YOUR_NEW_RUN_ID
python -m scripts.verify_predictions outputs/image/YOUR_NEW_RUN_ID/predictions_validation.csv
python -m scripts.verify_reproduction --reference_metrics outputs/image/20261001_clip_vitb32_seed42/metrics_validation.json --candidate_metrics outputs/image/YOUR_NEW_RUN_ID/metrics_validation.json
```

## Rebuild features instead

Without the companion cache, obtain the pinned CLIP weights and use a fresh cache folder:

```powershell
python -m src.image.extract_features --splits train validation --out_dir features/YOUR_NEW_CACHE
python -m src.image.train --features_dir features/YOUR_NEW_CACHE --run_id YOUR_NEW_RUN_ID
```

For all logged reproduction steps on Windows, after setup:

```powershell
./scripts/reproduce_image.ps1 -RunId YOUR_NEW_RUN_ID -DataDir $env:MEMOTION_DATA_DIR
```

The included three checkpoints contain classifier heads only; they are not the CLIP encoder.
Running them from the supplied cached features does not require encoder inference. Formal
training/evaluation reject limited caches. Existing result/cache directories are protected.
Reproduction outside the 0.01 Macro-F1 tolerance exits nonzero. Keep Test for final scoring.

If script execution is blocked, the reviewed script can be run with a process-only policy override:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ./scripts/reproduce_image.ps1 -RunId YOUR_NEW_RUN_ID -DataDir $env:MEMOTION_DATA_DIR
```

This full script extracts fresh features even when a companion cache exists, and checks the
shared checkpoint, independent training, and checkpoint reload. A cached-feature rerun is
faster and uses the earlier commands. Repeated commands require new output names.
The automatic Windows script expects `.venv/Scripts/python.exe`; other platforms can use
the documented Python commands and the same metric/prediction checks.
