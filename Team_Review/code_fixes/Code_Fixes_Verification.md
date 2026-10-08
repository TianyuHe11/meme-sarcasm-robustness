# Code fixes and verification — October 6, 2026

All four reported defects are fixed and verified. The training settings and dataset labels
are unchanged. These checks cover the image pipeline; they do not close the unrelated team
handover tasks recorded in the earlier Phase 1 audit.

## Fixed behavior

| Issue | Change | Verification |
|---|---|---|
| P1: repeated experiment ID overwrites results/checkpoint | Training rejects any existing output or checkpoint directory, validates run IDs, and reserves new directories exclusively. | Existing-result and checkpoint-only fixtures retain their hashes; repeating the real new run exits 1. |
| P1: limited extraction overwrites full caches; training accepts incomplete caches | Extraction requires a fresh directory. Limited runs default to a separate smoke directory. Training/evaluation validate complete counts, IDs/order, dataset labels, float32 dimensions, finite values, model/revision and feature type. New caches include SHA-256. | Existing full-cache and limited-overwrite commands exit 1. Real three-sample extraction succeeds separately; training/evaluation reject it without creating experiment outputs. Malformed-cache regression cases are rejected. |
| P2: reproduction mismatch returns success | Evaluation exits 1 outside tolerance or with missing/invalid reference data. The PowerShell pipeline checks both independent training against the original baseline and exact checkpoint-reload predictions. | Real deliberately mismatched evaluation exits 1. The logged command wrapper propagates failure. Exact 0.01 tolerance is accepted; values just above it fail. |
| P2: rounded probability disagrees with predicted label | Prediction CSVs retain inference precision. Verification and reproduction comparison use pandas round-trip parsing. | Float32/float64 neighbors of 0.5, exactly 0.5, and 0/1 retain values and satisfy the threshold check after CSV export. |

Full testing also exposed an existing Windows PowerShell inline-Python quoting error in
the environment step. It now calls `scripts.show_environment`, which passes on Windows
PowerShell 5.1. The first script launch was blocked by the local execution policy; testing
used a process-only execution-policy override for this reviewed local script. No persistent
execution-policy setting was changed. The two initial failed launch logs are retained.

## Results

- **15 regression tests passed**, including invalid extraction arguments, incomplete or
  corrupted caches, duplicate/wrong IDs, wrong labels/dimensions/dtypes, NaN/inf,
  threshold-boundary probabilities, and failed-comparison exit propagation.
- **9 real CLI checks passed**. A nonzero exit code is the expected result for the deliberate
  failure cases; see [the check results](negative_integration.json).
- **All 11 complete reproduction steps passed**, including reading all 6,992 images for
  dataset integrity, extracting fresh Train/Validation features, 30 training epochs,
  shared-checkpoint reevaluation, CSV verification, and the two reproduction comparisons.
- New run: `20261006_code_fixes_validation_v2`. Train: 5,593; Validation: 699; seed: 42; threshold: 0.5.
- Best epoch: **7**; Macro-F1: **0.527606**;
  Accuracy: **0.626609**. Original baseline Macro-F1:
  0.526579; difference: **0.001027**, within 0.01.
- Training, checkpoint reload, and a final replay under the final code produced
  **byte-identical 699-row prediction CSVs**, including probabilities. Predicted labels
  also match the existing Zhihan run. Test was inspected for integrity but was **not scored**.
- **50 existing artifact files retain their SHA-256 hashes**, covering old experiment
  outputs, checkpoints, feature caches and review files. One English workbook was open in
  another application and could not be hashed before the fixes. This task did not write it
  or any original review workbook. See [preservation evidence](protected_after.json).

## Evidence and reuse

- [Machine-readable results](checks.json)
- [Final regression output](logs/regression_tests_final.log)
- [Complete reproduction output](logs/full_reproduction_v2.log)
- [Real tolerance-failure output](logs/evaluate_outside_tolerance.log)
- [Final checkpoint replay](logs/final_checkpoint_replay.log)

From the repository root, set `MEMOTION_DATA_DIR`, then run:

```powershell
python -m unittest discover -s tests -v
./scripts/reproduce_image.ps1 -RunId YOUR_NEW_RUN_ID -DataDir $env:MEMOTION_DATA_DIR
```

Use a new experiment ID and extraction directory for every new run. Complete existing caches
can be reused with `--features_dir`; use a fresh `--out_dir` for repeat evaluation. Extraction
defaults to Train/Validation; Test extraction is explicit. Smoke caches are diagnostic only.
Older full caches without a stored SHA-256 remain supported through structural, provenance
and dataset checks; their metadata is not rewritten. New extractions add file hashes.

The current report is indexed in `Team_Review/README.md`. Earlier program-review and
Phase 1 audit reports remain intact as evidence of the pre-fix state. Publishing/sharing
and the multimodal interface confirmation remain separate team tasks.
