# Text Model: DistilBERT Baseline, Reproduction, and Robustness

## Purpose

The text pipeline provides a formal frozen DistilBERT baseline and retains the existing fine-tuned DistilBERT model as a supplementary comparator for the meme sarcasm detection project.

The following models are separate experiments:

- Formal frozen DistilBERT text-only baseline
- Existing fine-tuned DistilBERT text-only comparator
- Multimodal team's frozen-text MLP ablation

The fine-tuned text-only comparator should not be treated as the multimodal team's frozen-text MLP ablation.

## Current Status

- Portable dataset loading implemented.
- Unique run directories and overwrite protection implemented.
- Formal frozen baseline evaluated using seeds 42, 43, and 44.
- Existing fine-tuned comparator retained.
- Independent fine-tuned reproduction completed by a second team member.
- Independent 32-case manual review completed.
- Deterministic text robustness evaluation completed.
- Prediction-level robustness error analysis completed.
- Robustness plots generated.
- Canonical corrupted validation text prepared for matched multimodal evaluation.
- All three requested PR robustness revisions implemented and locally verified.

---

## Data

Do not modify or copy the original dataset into the repository.

Set the local dataset location from the repository root:

`export MEMOTION_DATA_DIR="/path/to/MMSoc_Memotion_exported"`

The directory must contain:

- `train/metadata.csv`
- `validation/metadata.csv`
- `test/metadata.csv`

Expected split sizes:

| Split | Samples |
|---|---:|
| Train | 5593 |
| Validation | 699 |
| Test | 700 |

The fixed project splits, sample IDs, and labels must remain unchanged.

The training and evaluation scripts also accept an explicit dataset path through `--data_dir`.

### Environment Setup

Use a clean Python environment with the project dependencies installed.

Record Python and package versions when reproducing experiments.

`python --version`

`python -c "import torch; print('torch', torch.__version__)"`

`python -c "import transformers; print('transformers', transformers.__version__)"`

`python -c "import sklearn; print('scikit-learn', sklearn.__version__)"`

`python -c "import pandas; print('pandas', pandas.__version__)"`

`python -c "import numpy; print('numpy', numpy.__version__)"`

Verify portable dataset loading:

`python -c "from src.common.data import get_data_dir; print(get_data_dir())"`

The independent reviewer reported that the legacy `src/verify_dataset.py` failed because of its hard-coded dataset path. Subsequent training, evaluation, and prediction verification succeeded using the portable pipeline.

---

## Formal Frozen DistilBERT Baseline

The formal text baseline freezes the DistilBERT encoder.

### Configuration

- Model: `distilbert/distilbert-base-uncased`
- Model revision: `1c4513b2eedbda136f57676a34eea67aba266e5c`
- Maximum length: 128
- Batch size: 16
- Learning rate: 0.001
- Epochs: 5
- Weight decay: 0.01
- Threshold: 0.5
- Encoder: frozen (`freeze_encoder = true`)
- Selection metric: validation Macro-F1
- Training seeds: 42, 43, and 44

### Training Commands

Run from the repository root:

`python -m src.text.train --config configs/text_frozen.json --run_id distilbert_frozen_seed42 --seed 42`

`python -m src.text.train --config configs/text_frozen.json --run_id distilbert_frozen_seed43 --seed 43`

`python -m src.text.train --config configs/text_frozen.json --run_id distilbert_frozen_seed44 --seed 44`

### Evaluation Commands

`python -m src.text.evaluate --run_id distilbert_frozen_seed42`

`python -m src.text.evaluate --run_id distilbert_frozen_seed43`

`python -m src.text.evaluate --run_id distilbert_frozen_seed44`

Each evaluation must produce exactly 699 validation predictions.

### Results

| Seed | Macro-F1 | Accuracy | F1 Class 0 | F1 Class 1 | Best Epoch |
|---|---:|---:|---:|---:|---:|
| 42 | 0.4953 | 0.6037 | 0.2613 | 0.7292 | 2 |
| 43 | 0.4804 | 0.6967 | 0.1452 | 0.8157 | 3 |
| 44 | 0.4744 | 0.5751 | 0.2443 | 0.7045 | 3 |

Mean Macro-F1 across the three seeds is approximately 0.4834.

Class 0 remains substantially weaker than class 1 across all three frozen runs.

The seed-42 frozen model is used for the detailed robustness evaluation.

The aggregate results can be generated using:

`python -m src.text.summarize_frozen_runs`

The committed summary is available at:

`Team_Review/text/frozen_baseline_three_seed_summary.csv`

Individual metrics and validation predictions are available in:

`Team_Review/text/frozen_runs/`

---

## Fine-Tuned DistilBERT Comparator

The existing fine-tuned DistilBERT result is retained as a supplementary comparator.

### Reference Configuration

- Model: `distilbert/distilbert-base-uncased`
- Model revision: `1c4513b2eedbda136f57676a34eea67aba266e5c`
- Seed: 42
- Maximum length: 128
- Batch size: 16
- Learning rate: 1e-5
- Epochs: 3
- Weight decay: 0.01
- Threshold: 0.5
- Encoder: fine-tuned (`freeze_encoder = false`)
- Selection metric: validation Macro-F1

### Reference Validation Results

| Metric | Reference |
|---|---:|
| Macro-F1 | 0.482030 |
| Accuracy | 0.586552 |
| Class 0 Precision | 0.2143 |
| Class 0 Recall | 0.2981 |
| Class 0 F1 | 0.249351 |
| Class 1 Precision | 0.7621 |
| Class 1 Recall | 0.6729 |
| Class 1 F1 | 0.714709 |

The original fine-tuned checkpoint was re-evaluated using the standardized evaluator and reproduced the recorded reference validation metrics.

The original reference result is retained and is not replaced by later reproduction runs.

---

## Independent Fine-Tuned Reproduction

Status: Completed by a second team member.

### Reproduction Commands

Train using a separate run directory:

`python -m src.text.train --config configs/text_finetuned.json --run_id distilbert_finetuned_reproduction_seed42 --seed 42`

Evaluate:

`python -m src.text.evaluate --run_id distilbert_finetuned_reproduction_seed42`

Expected output directory:

`outputs/text/distilbert_finetuned_reproduction_seed42/`

Expected artifacts:

- `config.json`
- `best_model.pt`
- `training_info.json`
- `training_log.csv`
- `metrics_validation.json`
- `predictions_validation.csv`
- `confusion_matrix_validation.png`

### Independent Reproduction Results

The second team member independently retrained the fine-tuned DistilBERT model using seed 42 on MPS.

| Metric | Reference | Independent Reproduction | Difference |
|---|---:|---:|---:|
| Validation Macro-F1 | 0.482030 | 0.478606 | -0.003424 |
| Class 0 F1 | 0.249351 | 0.198142 | -0.051209 |

The independent reproduction satisfies D11's Macro-F1 tolerance of ±0.01.

However, the reproduction is not prediction-identical to the reference:

- 118 of 699 predicted labels differ.
- Class 0 F1 is lower in the independent reproduction.
- Recomputed metrics match the saved predictions.

The aggregate Macro-F1 reproduction requirement is therefore satisfied, but the differences in individual predictions and minority-class performance remain documented limitations.

### Scope of Independent Verification

The second team member independently verified:

- Clean fine-tuned retraining
- Saved validation predictions and recomputed metrics
- Deterministic generation of all 6,291 corrupted texts
- Independence of perturbation generation from sample ordering
- Independence of perturbation generation from changes to the global random-number generator

The independent reviewer did not rerun the three frozen training experiments or full robustness inference.

The text-model author subsequently reran robustness inference using both existing checkpoints after implementing the PR revisions. These checks are separate from the independent reproduction.

### Reproduction Evidence

The full reproduction record, environment details, verification instructions, and reviewer recommendations are available in the second team member's review report:

[Independent reproduction and verification evidence](https://github.com/TianyuHe11/meme-sarcasm-robustness/tree/cab6e82/Team_Review/text/pr3_review_20261113)

No additional independent reproduction is required for the current PR revisions.

---

## Manual Review

Status: Completed and reviewed by a second team member.

The existing manual-review file contains 32 validation examples:

- 8 correct class 0 examples
- 8 incorrect class 0 examples
- 8 correct class 1 examples
- 8 incorrect class 1 examples

The examples are retained without relabeling or removing cases.

Observed class 0 failure patterns in the original review include:

- Ironic or sarcastic-looking wording being predicted as sarcasm even when labeled class 0.
- Noisy or fragmented OCR.
- Text whose interpretation appears to depend on the associated image.
- Culturally or context-dependent jokes.
- Borderline examples with probabilities near the decision threshold.

These patterns should be interpreted in the context of the selected 32 examples and should not be generalized to the entire dataset without further evidence.

Explanations involving missing visual information remain hypotheses until supported by matched multimodal predictions and case review.

The second team member's completed review is available at:

[Independent 32-case manual review](https://github.com/TianyuHe11/meme-sarcasm-robustness/blob/cab6e82/Team_Review/text/manual_review_second_member.md)

No repeated manual review is required for the current PR revisions.

---

## Text Robustness Protocol

The reusable perturbation module is implemented in:

`src/text/perturbations.py`

The module evaluates:

- Character deletion
- Character substitution
- Word deletion

Each perturbation is evaluated at 5%, 10%, and 20%.

The fixed perturbation seed is 2026.

### Perturbation Rules

Character deletion:

- Denominator: number of non-whitespace characters.
- Selected characters are deleted.
- Whitespace is not selected directly.

Character substitution:

- Denominator: number of non-whitespace characters.
- Selected characters are replaced by a different ASCII letter or digit.
- Whitespace remains unchanged.

Word deletion:

- Denominator: number of whitespace-separated words.
- Selected words are removed.

The number of modified units is calculated using:

`round(rate * eligible_count)`

Additional rules:

- Perturbations are deterministic for a given sample ID, perturbation type, rate, and seed.
- Random-number generation is independent of global RNG state.
- Empty or blank input is normalized to `[NO_TEXT]`.
- Existing `[NO_TEXT]` placeholders are preserved without corruption.
- Empty or blank resulting text becomes `[NO_TEXT]`.
- Validation sample IDs and ordering are preserved.
- Labels are not modified.
- Images are not modified.

The original hashing, sampling, substitution alphabet, rounding rule, and perturbation seed remain unchanged.

### Missing-Text Preservation

Following PR review, `[NO_TEXT]` is now treated as a protected missing-text marker rather than ordinary text.

For example, `[NO_TEXT]` remains `[NO_TEXT]` under all three perturbation types, instead of becoming a corrupted placeholder such as `[NO_TEX]`.

Regression tests cover:

- Missing input represented by `None`
- Empty strings
- Whitespace-only strings
- Existing `[NO_TEXT]` placeholders
- Deterministic perturbation generation
- Empty-result handling

Run the tests from the repository root:

`PYTHONPATH=. python tests/test_text_perturbations.py`

Verified test output:

- PASS: Missing-text preservation
- PASS: Deterministic perturbations
- PASS: Empty-result handling
- All perturbation tests passed.

---

## Unchanged-Example Counts

The robustness summaries now report:

- `n_samples`
- `n_unchanged`
- `unchanged_fraction`

An example is counted as unchanged when its original and perturbed text strings are exactly equal.

The existing rounding rule can result in zero modified units, particularly for short texts.

### Validation Counts

| Condition | Total | Unchanged | Changed | Unchanged Percentage |
|---|---:|---:|---:|---:|
| Clean | 699 | 699 | 0 | 100.0% |
| Character deletion 5% | 699 | 8 | 691 | 1.1% |
| Character deletion 10% | 699 | 1 | 698 | 0.1% |
| Character deletion 20% | 699 | 0 | 699 | 0.0% |
| Character substitution 5% | 699 | 8 | 691 | 1.1% |
| Character substitution 10% | 699 | 1 | 698 | 0.1% |
| Character substitution 20% | 699 | 0 | 699 | 0.0% |
| Word deletion 5% | 699 | 256 | 443 | 36.6% |
| Word deletion 10% | 699 | 53 | 646 | 7.6% |
| Word deletion 20% | 699 | 9 | 690 | 1.3% |

These counts are identical for both text-model runs because they use the same corrupted validation text.

All 699 validation examples remain included in every evaluation condition.

Unchanged examples are not excluded from Macro-F1, accuracy, or per-class metrics.

The relatively high proportion of unchanged examples at low word-deletion rates should be considered when interpreting word-deletion robustness. The requested perturbation rate does not guarantee that every example is modified.

---

## Running Robustness Evaluation

Use the existing trained model checkpoints.

Frozen baseline:

`python -m src.text.evaluate_robustness --run_id distilbert_frozen_seed42`

Fine-tuned reference:

`python -m src.text.evaluate_robustness --run_id distilbert_finetuned_reference_seed42`

The evaluator uses the saved model configuration and checkpoint from the specified run directory.

These commands perform evaluation only and do not retrain the models.

The fine-tuned reference run must contain the original reference checkpoint. A newly trained reproduction checkpoint should not be substituted for the original reference.

---

## Frozen Seed-42 Robustness Results

Clean validation Macro-F1: 0.495281.

| Condition | Macro-F1 | Degradation |
|---|---:|---:|
| Clean | 0.495281 | 0.000000 |
| Character deletion 5% | 0.469043 | 0.026238 |
| Character deletion 10% | 0.405464 | 0.089816 |
| Character deletion 20% | 0.264812 | 0.230468 |
| Character substitution 5% | 0.443578 | 0.051702 |
| Character substitution 10% | 0.368970 | 0.126311 |
| Character substitution 20% | 0.247511 | 0.247769 |
| Word deletion 5% | 0.489711 | 0.005570 |
| Word deletion 10% | 0.493343 | 0.001938 |
| Word deletion 20% | 0.492651 | 0.002629 |

### Observed Behavior

- Character-level corruption causes substantial degradation.
- Degradation increases strongly as character corruption reaches 20%.
- Character substitution at 20% produces the largest observed Macro-F1 decrease.
- Word deletion causes substantially smaller changes than character corruption.
- Low-rate word deletion leaves a considerable proportion of examples unchanged.

These observations do not by themselves establish why the model responds differently to character-level and word-level corruption.

---

## Fine-Tuned Comparator Robustness Results

Clean validation Macro-F1: 0.482030.

| Condition | Macro-F1 | Degradation |
|---|---:|---:|
| Clean | 0.482030 | 0.000000 |
| Character deletion 5% | 0.494975 | -0.012946 |
| Character deletion 10% | 0.475342 | 0.006688 |
| Character deletion 20% | 0.503276 | -0.021247 |
| Character substitution 5% | 0.493217 | -0.011187 |
| Character substitution 10% | 0.501348 | -0.019318 |
| Character substitution 20% | 0.455947 | 0.026083 |
| Word deletion 5% | 0.497668 | -0.015639 |
| Word deletion 10% | 0.473158 | 0.008871 |
| Word deletion 20% | 0.473914 | 0.008116 |

Degradation is defined as clean Macro-F1 minus perturbed Macro-F1. Negative degradation indicates an observed increase in Macro-F1.

Some perturbations increase Macro-F1 relative to the clean fine-tuned score.

This is reported as an observed validation result only and should not be interpreted as evidence that corrupted text improves model understanding.

Prediction-level analysis shows that corruption causes both beneficial and harmful prediction changes.

---

## Prediction-Level Robustness Error Analysis

Prediction changes are categorized as:

- `stayed_correct`: correct before and after corruption.
- `corruption_hurt`: correct on clean text, wrong after corruption.
- `corruption_helped`: wrong on clean text, correct after corruption.
- `stayed_wrong`: wrong before and after corruption.

The detailed error-analysis export also includes `text_unchanged`, indicating whether the original and perturbed text strings are identical.

### Analysis Commands

`python -m src.text.analyze_robustness_errors --run_id distilbert_frozen_seed42`

`python -m src.text.analyze_robustness_errors --run_id distilbert_finetuned_reference_seed42`

The analysis verifies sample alignment, ground-truth labels, experiment metadata, perturbation conditions, and perturbation seeds before combining predictions.

### Frozen Seed-42 Error Summary

| Condition | Stayed Correct | Corruption Hurt | Corruption Helped | Stayed Wrong |
|---|---:|---:|---:|---:|
| Character deletion 5% | 318 | 104 | 44 | 233 |
| Character deletion 10% | 225 | 197 | 64 | 213 |
| Character deletion 20% | 91 | 331 | 104 | 173 |
| Character substitution 5% | 297 | 125 | 38 | 239 |
| Character substitution 10% | 175 | 247 | 83 | 194 |
| Character substitution 20% | 81 | 341 | 107 | 170 |
| Word deletion 5% | 408 | 14 | 10 | 267 |
| Word deletion 10% | 393 | 29 | 27 | 250 |
| Word deletion 20% | 378 | 44 | 33 | 244 |

At 20% character substitution, 341 previously correct predictions become incorrect, while 107 previously incorrect predictions become correct.

This is consistent with the substantial performance degradation observed for that condition.

### Fine-Tuned Comparator Error Summary

| Condition | Stayed Correct | Corruption Hurt | Corruption Helped | Stayed Wrong |
|---|---:|---:|---:|---:|
| Character deletion 5% | 365 | 45 | 70 | 219 |
| Character deletion 10% | 347 | 63 | 82 | 207 |
| Character deletion 20% | 339 | 71 | 134 | 155 |
| Character substitution 5% | 345 | 65 | 62 | 227 |
| Character substitution 10% | 311 | 99 | 93 | 196 |
| Character substitution 20% | 245 | 165 | 103 | 186 |
| Word deletion 5% | 400 | 10 | 21 | 268 |
| Word deletion 10% | 380 | 30 | 26 | 263 |
| Word deletion 20% | 357 | 53 | 48 | 241 |

At 20% character deletion, 71 previously correct predictions become incorrect, while 134 previously incorrect predictions become correct.

This demonstrates that corruption changes the distribution of correct and incorrect predictions on the validation set.

It does not establish that the corrupted text improves semantic understanding.

---

## Prediction Export Schema

The standard clean validation prediction export retains the seven shared project fields:

| Field | Description |
|---|---|
| `sample_id` | Unique sample identifier |
| `true_label` | Ground-truth binary label |
| `predicted_label` | Predicted binary label |
| `probability_1` | Predicted sarcasm probability |
| `model_name` | Model name |
| `split` | Dataset split |
| `seed` | Model training seed |

Following PR review, all robustness prediction exports retain these seven fields and include six additional experiment fields:

| Field | Description |
|---|---|
| `run_id` | Unique model run identifier |
| `encoder_mode` | Frozen or fine-tuned encoder |
| `condition` | Complete experiment condition |
| `perturbation` | Perturbation type |
| `rate` | Requested perturbation severity |
| `perturbation_seed` | Seed used for text corruption |

The `seed` field refers to the model training seed, while `perturbation_seed` refers to the text corruption seed.

Clean robustness predictions use:

- `condition = clean`
- `perturbation = none`
- `rate = 0.0`

Both the detailed error-analysis tables and aggregate robustness error summaries retain the experiment metadata.

The robustness summaries also retain the original `perturb_seed` field for backward compatibility.

The canonical shared corrupted-text CSV retains its existing schema, including `perturb_seed`, to preserve compatibility with the multimodal pipeline.

Experiment identification no longer depends solely on prediction filenames.

### Prediction Exports

Frozen baseline:

`Team_Review/text/robustness/predictions/frozen_seed42/`

Fine-tuned reference:

`Team_Review/text/robustness/predictions/finetuned_reference/`

There are 20 prediction CSV files in total:

- 10 conditions for the frozen model.
- 10 conditions for the fine-tuned model.
- 699 validation predictions per condition.

---

## Robustness Outputs

Generated robustness artifacts are stored under:

`outputs/text/<run_id>/robustness/`

Artifacts include:

- `robustness_summary.csv`
- `corrupted_validation_text.csv`
- `perturbation_protocol.json`
- `predictions_clean.csv`
- One prediction CSV for each perturbation condition
- `robustness_error_analysis.csv`
- `robustness_error_summary.csv`
- `robustness_macro_f1.png`
- `robustness_degradation.png`
- `robustness_per_class_f1.png`

Selected review and handoff artifacts are available under:

`Team_Review/text/robustness/`

These include the updated robustness summaries, detailed error-analysis tables, prediction exports, perturbation protocol, and robustness plots.

### Plot Generation

`python -m src.text.plot_robustness --run_id distilbert_frozen_seed42`

`python -m src.text.plot_robustness --run_id distilbert_finetuned_reference_seed42`

The original plots remain applicable because the reported robustness metrics did not change after the PR revisions.

---

## PR Review Revisions

All three requested robustness pipeline revisions have been implemented.

### 1. Preserve Missing-Text Placeholders

Completed.

- Missing and blank text is normalized to `[NO_TEXT]`.
- Existing `[NO_TEXT]` placeholders are preserved under all perturbations.
- Empty perturbation results become `[NO_TEXT]`.
- Regression tests pass.
- The original perturbation algorithm and random-number generation remain unchanged.

### 2. Report Unchanged Examples

Completed.

- Added `n_samples`, `n_unchanged`, and `unchanged_fraction`.
- Added unchanged-example reporting during robustness evaluation.
- Added `text_unchanged` to detailed error analysis.
- Verified unchanged counts for all nine perturbation conditions.
- Confirmed the independent reviewer's word-deletion counts of 256, 53, and 9.

All validation examples remain included in the reported metrics.

### 3. Include Complete Experiment Metadata

Completed.

- Robustness prediction exports retain all seven standard prediction fields.
- Added model run ID, encoder mode, condition, perturbation, rate, and perturbation seed.
- Detailed error-analysis tables retain experiment metadata.
- Aggregate error summaries retain experiment metadata.
- Added consistency checks when combining predictions and corrupted text.
- Packaged all 20 updated robustness prediction files for review.

### Post-Revision Verification

The following checks were completed locally by the text-model author:

- Python syntax checks passed.
- All perturbation regression tests passed.
- Portable dataset loading succeeded.
- Both existing model checkpoints were loaded successfully.
- Full robustness inference was rerun for the frozen seed-42 model.
- Full robustness inference was rerun for the fine-tuned reference model.
- Both prediction-level error analyses were regenerated.
- Original Macro-F1, accuracy, and per-class F1 results remained unchanged to the displayed precision.
- Original prediction-change counts remained unchanged.
- Both regenerated corrupted-text files were byte-for-byte identical to the original canonical handoff file.
- Updated prediction and error-analysis CSV headers were checked for the required experiment metadata.
- All 20 prediction files were packaged for review.

No model retraining was required for these revisions.

---

## Multimodal Handoff

The multimodal team should use the canonical corrupted validation text:

`Team_Review/text/robustness/corrupted_validation_text.csv`

This file contains 6,291 corrupted-text records representing 699 validation examples across nine perturbation conditions.

The post-revision corrupted-text files were verified to be byte-for-byte identical to this original handoff file.

Existing multimodal experiments using this canonical file remain compatible with the revised text robustness pipeline. No multimodal rerun is required solely because of these PR revisions.

The multimodal evaluator should:

- Select the required perturbation condition.
- Join examples by `sample_id`.
- Use the same fixed validation examples.
- Replace only the text input with `perturbed_text`.
- Leave the corresponding image unchanged.
- Preserve ground-truth labels.
- Use the same perturbation names, rates, and seed.
- Report Macro-F1, degradation, and per-class metrics.

The perturbation protocol is documented in:

`Team_Review/text/robustness/perturbation_protocol.json`

Required conditions:

- `clean`
- `char_delete_5pct`
- `char_delete_10pct`
- `char_delete_20pct`
- `char_substitute_5pct`
- `char_substitute_10pct`
- `char_substitute_20pct`
- `word_delete_5pct`
- `word_delete_10pct`
- `word_delete_20pct`

The matched cross-model analysis should identify cases where:

- The text-only model becomes incorrect while the multimodal model remains correct.
- Both models become incorrect.
- The multimodal model becomes incorrect while the text-only model remains correct.
- Both models remain correct.

Cases where multimodal remains correct while text-only fails are candidates for investigating whether visual information compensated for corrupted text.

This interpretation requires inspection of the corresponding examples and should not be treated as established solely from prediction differences.

---

## Completion Status

### Completed Text-Side Requirements

- Portable dataset configuration
- Runnable text training and evaluation code
- Unique experiment run directories
- Formal three-seed frozen DistilBERT baseline
- Retained fine-tuned DistilBERT comparator
- Standardized validation prediction exports
- Independent fine-tuned reproduction within D11 tolerance
- Independent 32-case manual review
- Reusable deterministic perturbation module
- Character deletion, character substitution, and word deletion
- Perturbation rates of 5%, 10%, and 20%
- Fixed perturbation seed and documented protocol
- Missing-text placeholder preservation
- Unchanged-example reporting
- Complete experiment metadata in robustness exports
- Clean and perturbed robustness metrics
- Per-class robustness metrics
- Robustness plots
- Prediction-level robustness error analysis
- Canonical corrupted validation text
- Multimodal handoff instructions
- All three requested PR revisions and local regression checks

### Remaining Project-Level Items

- Confirm the revised PR satisfies the reviewer's requests.
- Complete the PR approval and merge process.
- Integrate or reference the matched multimodal robustness comparison and cross-model case review in the final project documentation, as applicable.

The independent reproduction and manual review are complete and do not need to be repeated.

The three requested text robustness pipeline revisions have been implemented and locally verified.