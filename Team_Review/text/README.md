# Fine-Tuned DistilBERT Independent Reproduction

## Purpose

This reproduction checks the existing text-team fine-tuned DistilBERT comparator.

This is separate from the formal frozen DistilBERT baseline.

The multimodal team's frozen-text MLP ablation is also a separate model and should not be treated as this fine-tuned text-only comparator.

---

## Reference Run

Configuration:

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

Recorded reference validation results:

| Metric | Reference |
|---|---:|
| Macro-F1 | 0.4820 |
| Accuracy | 0.5866 |
| Class 0 Precision | 0.2143 |
| Class 0 Recall | 0.2981 |
| Class 0 F1 | 0.2494 |
| Class 1 Precision | 0.7621 |
| Class 1 Recall | 0.6729 |
| Class 1 F1 | 0.7147 |

The original fine-tuned result is retained as a supplementary comparator and is not replaced by later reproduction runs.

---

## Data

Do not modify or copy the dataset into the repository.

Set the local dataset location with:

`export MEMOTION_DATA_DIR="/path/to/MMSoc_Memotion_exported"`

The directory must contain:

- `train/metadata.csv`
- `validation/metadata.csv`
- `test/metadata.csv`

The fixed project splits must be used without modification.

Expected split sizes:

- Train: 5593
- Validation: 699
- Test: 700

The project can also receive the dataset path explicitly through `--data_dir`.

---

## Environment Setup

The reproducing member should use a clean Python environment and install the project dependencies.

Record environment information before running the experiment.

Commands:

`python --version`

`python -c "import torch; print('torch', torch.__version__)"`

`python -c "import transformers; print('transformers', transformers.__version__)"`

`python -c "import sklearn; print('scikit-learn', sklearn.__version__)"`

`python -c "import pandas; print('pandas', pandas.__version__)"`

`python -c "import numpy; print('numpy', numpy.__version__)"`

Save the package versions in `environment.txt`.

If available, also run:

`python scripts/show_environment.py`

---

## Dataset Verification

From the repository root, verify the fixed dataset splits.

Use the repository's dataset-verification script if available.

Confirm:

- Train: 5593
- Validation: 699
- Test: 700

Do not alter split membership or labels during reproduction.

---

## Reproduction Training Command

Run:

`python -m src.text.train --config configs/text_finetuned.json --run_id distilbert_finetuned_reproduction_seed42 --seed 42`

The run should report:

- Encoder mode: `fine_tuned`
- Seed: `42`
- Training samples: `5593`
- Validation samples: `699`

The run is stored in its own directory to prevent silent overwriting of the original reference experiment.

---

## Evaluation Command

After training, run:

`python -m src.text.evaluate --run_id distilbert_finetuned_reproduction_seed42`

Evaluation must produce exactly 699 validation predictions.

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

The validation prediction file should use the shared project prediction fields:

- `sample_id`
- `true_label`
- `predicted_label`
- `probability_1`
- `model_name`
- `split`
- `seed`

---

## Reproduction Record

Reviewer / reproducing member:

- Name:
- Date:
- Machine / GPU:
- Operating system:
- Python:
- PyTorch:
- Transformers:
- scikit-learn:
- pandas:
- numpy:

### Commands Used

Record the exact commands used here.

### Observed Results

| Metric | Reference | Reproduction | Difference |
|---|---:|---:|---:|
| Macro-F1 | 0.4820 | | |
| Accuracy | 0.5866 | | |
| Class 0 Precision | 0.2143 | | |
| Class 0 Recall | 0.2981 | | |
| Class 0 F1 | 0.2494 | | |
| Class 1 Precision | 0.7621 | | |
| Class 1 Recall | 0.6729 | | |
| Class 1 F1 | 0.7147 | | |

---

## Reproduction Conclusion

Record whether the independent run:

- reproduced the reference closely;
- produced small expected numerical variation; or
- showed a material discrepancy requiring investigation.

Do not overwrite the original reference metrics with the reproduction results.

Any discrepancies should be documented explicitly.

Independent reproduction is not considered complete until another team member performs the run and records the environment, commands, metrics, and conclusion above.

---

# Text Pipeline Status

The text pipeline currently includes:

- Portable data loading through `MEMOTION_DATA_DIR` or `--data_dir`
- Unique run directories with overwrite protection
- Correct distinction between frozen and fine-tuned DistilBERT runs
- Saved run configuration, seed, model revision, logs, and checkpoints
- Formal frozen DistilBERT baseline runs for seeds 42, 43, and 44
- Existing fine-tuned DistilBERT result retained as a supplementary comparator
- Standardized validation metrics and 699-row prediction files
- Existing 32-case manual review retained without relabeling or removing examples
- Deterministic text perturbations at 5%, 10%, and 20%
- Character deletion, character substitution, and word deletion perturbations
- Shared corrupted validation text for matched multimodal evaluation
- Text robustness evaluation for the formal frozen seed-42 model
- Text robustness evaluation for the existing fine-tuned comparator
- Prediction-level robustness error analysis
- Robustness plots
- Independent reproduction instructions for the fine-tuned comparator

The remaining items that require another team member or the multimodal team are listed at the end of this document.

---

# Formal Frozen DistilBERT Baseline

The formal text baseline freezes the DistilBERT encoder.

Three seeds were evaluated: 42, 43, and 44.

| Seed | Macro-F1 | Accuracy | F1 Class 0 | F1 Class 1 | Best Epoch |
|---|---:|---:|---:|---:|---:|
| 42 | 0.4953 | 0.6037 | 0.2613 | 0.7292 | 2 |
| 43 | 0.4804 | 0.6967 | 0.1452 | 0.8157 | 3 |
| 44 | 0.4744 | 0.5751 | 0.2443 | 0.7045 | 3 |

Mean frozen-baseline Macro-F1 across the three seeds is approximately:

`0.4834`

Class 0 remains substantially weaker than class 1 across all three frozen runs.

The seed-42 frozen model is used for the detailed robustness evaluation below.

---

# Fine-Tuned Comparator

The existing fine-tuned DistilBERT result is retained as a supplementary comparator.

It is not the same model as:

- the formal frozen DistilBERT baseline; or
- the multimodal team's frozen-text MLP ablation.

Reference configuration:

- Seed: 42
- Learning rate: 1e-5
- Epochs: 3
- Batch size: 16
- Weight decay: 0.01
- Threshold: 0.5
- `freeze_encoder = false`

Reference validation results:

- Macro-F1: 0.4820
- Accuracy: 0.5866
- Class 0 Precision: 0.2143
- Class 0 Recall: 0.2981
- Class 0 F1: 0.2494
- Class 1 Precision: 0.7621
- Class 1 Recall: 0.6729
- Class 1 F1: 0.7147

The original fine-tuned checkpoint was re-evaluated using the standardized evaluator and reproduced the recorded validation metrics above.

---

# Manual Review

The existing manual-review file contains 32 validation examples:

- 8 correct class 0 examples
- 8 incorrect class 0 examples
- 8 correct class 1 examples
- 8 incorrect class 1 examples

The examples are retained without relabeling or removing cases.

Observed class 0 failure patterns include:

- ironic or sarcastic-looking wording being predicted as sarcasm even when labeled class 0;
- noisy or fragmented OCR;
- text whose interpretation appears to depend on the associated image;
- culturally or context-dependent jokes;
- borderline examples with probabilities near the decision threshold.

These should be treated as observed patterns in the selected examples.

Explanations involving missing visual information are hypotheses until they are checked against the matched multimodal predictions.

Reviewer confirmation of the manual review should be recorded before the final project submission.

---

# Text Robustness Protocol

The reusable perturbation module evaluates:

- character deletion;
- character substitution;
- word deletion.

Each perturbation is evaluated at:

- 5%;
- 10%;
- 20%.

The fixed perturbation seed is:

`2026`

## Perturbation Rules

Character deletion:

- Denominator: number of non-whitespace characters
- Selected characters are deleted
- Whitespace is not selected directly

Character substitution:

- Denominator: number of non-whitespace characters
- Selected characters are replaced by a different ASCII letter or digit
- Whitespace remains unchanged

Word deletion:

- Denominator: number of whitespace-separated words
- Selected words are removed

Number of modified units:

`round(rate × eligible_count)`

Additional rules:

- Perturbations are deterministic for a given sample ID, perturbation type, rate, and seed
- Empty or blank resulting text becomes `[NO_TEXT]`
- Validation sample IDs are preserved
- Validation order is preserved
- Labels are not modified
- Images are not modified

---

# Frozen Seed-42 Robustness Results

Clean frozen seed-42 validation Macro-F1:

`0.4953`

| Condition | Macro-F1 | Degradation |
|---|---:|---:|
| Clean | 0.4953 | 0.0000 |
| Character deletion 5% | 0.4690 | 0.0262 |
| Character deletion 10% | 0.4055 | 0.0898 |
| Character deletion 20% | 0.2648 | 0.2305 |
| Character substitution 5% | 0.4436 | 0.0517 |
| Character substitution 10% | 0.3690 | 0.1263 |
| Character substitution 20% | 0.2475 | 0.2478 |
| Word deletion 5% | 0.4897 | 0.0056 |
| Word deletion 10% | 0.4933 | 0.0019 |
| Word deletion 20% | 0.4927 | 0.0026 |

Observed behavior:

- Character-level corruption causes substantial degradation.
- Degradation increases strongly as character corruption reaches 20%.
- Character substitution at 20% produces the largest observed Macro-F1 decrease.
- Word deletion causes substantially smaller changes than character corruption in this experiment.

These are empirical observations from the validation results.

They do not by themselves establish why the model reacts differently to character-level and word-level corruption.

---

# Fine-Tuned Comparator Robustness Results

Clean fine-tuned validation Macro-F1:

`0.4820`

| Condition | Macro-F1 | Degradation |
|---|---:|---:|
| Clean | 0.4820 | 0.0000 |
| Character deletion 5% | 0.4950 | -0.0129 |
| Character deletion 10% | 0.4753 | 0.0067 |
| Character deletion 20% | 0.5033 | -0.0212 |
| Character substitution 5% | 0.4932 | -0.0112 |
| Character substitution 10% | 0.5013 | -0.0193 |
| Character substitution 20% | 0.4559 | 0.0261 |
| Word deletion 5% | 0.4977 | -0.0156 |
| Word deletion 10% | 0.4732 | 0.0089 |
| Word deletion 20% | 0.4739 | 0.0081 |

Some perturbations increase Macro-F1 relative to the clean fine-tuned score.

This is reported as an observed result only.

It should not be interpreted as evidence that corrupted text improves model understanding.

Prediction-level analysis shows that corruption can cause both beneficial and harmful prediction flips.

---

# Prediction-Level Robustness Error Analysis

Prediction changes were categorized as:

- `stayed_correct`: correct before and after corruption
- `corruption_hurt`: correct on clean text, wrong after corruption
- `corruption_helped`: wrong on clean text, correct after corruption
- `stayed_wrong`: wrong before and after corruption

## Frozen Seed-42 Error Summary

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

The frozen model shows a large increase in harmful prediction flips under heavy character corruption.

For example, at 20% character substitution:

- 341 previously correct predictions become incorrect
- 107 previously incorrect predictions become correct

This is consistent with the large Macro-F1 degradation observed for that condition.

## Fine-Tuned Comparator Error Summary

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

For several fine-tuned conditions, the number of examples helped by corruption is similar to or greater than the number harmed.

For example, at 20% character deletion:

- 71 previously correct predictions become incorrect
- 134 previously incorrect predictions become correct

This helps explain why Macro-F1 increases for that condition.

This result reflects prediction redistribution on the validation set and should not be interpreted as evidence that corruption improves semantic understanding.

---

# Robustness Outputs

Robustness artifacts are stored under the corresponding run directory in:

`outputs/text/<run_id>/robustness/`

Generated artifacts include:

- `robustness_summary.csv`
- `corrupted_validation_text.csv`
- `perturbation_protocol.json`
- clean prediction CSV
- one prediction CSV for each perturbation condition
- `robustness_error_analysis.csv`
- `robustness_error_summary.csv`
- `robustness_macro_f1.png`
- `robustness_degradation.png`
- `robustness_per_class_f1.png`

Selected review and handoff artifacts are also copied into:

`Team_Review/text/robustness/`

---

# Multimodal Handoff

The multimodal team should use the canonical corrupted validation text:

`Team_Review/text/robustness/corrupted_validation_text.csv`

The file contains the exact corrupted text used by the text robustness evaluator.

The multimodal evaluator should:

- join examples by `sample_id`;
- use the same fixed validation examples;
- replace only the text input with `perturbed_text`;
- leave the corresponding image unchanged;
- use the same perturbation names and rates;
- report Macro-F1;
- report Macro-F1 degradation relative to clean performance;
- report per-class precision, recall, and F1.

The perturbation definition is documented in:

`Team_Review/text/robustness/perturbation_protocol.json`

The required conditions are:

- clean
- `char_delete_5pct`
- `char_delete_10pct`
- `char_delete_20pct`
- `char_substitute_5pct`
- `char_substitute_10pct`
- `char_substitute_20pct`
- `word_delete_5pct`
- `word_delete_10pct`
- `word_delete_20pct`

Once the multimodal prediction files are available, the final cross-model analysis should identify cases where:

- text-only becomes incorrect but multimodal remains correct;
- both models become incorrect;
- multimodal becomes incorrect while text-only remains correct;
- both models remain correct.

Cases where multimodal remains correct while the text-only model fails are candidates for investigating whether visual information compensated for corrupted text.

That interpretation should only be made after reviewing the corresponding examples.

---

# Remaining External Requirements

The implementation and experiments that can be completed independently on the text side are substantially complete.

The following items still require another person or the multimodal team.

## Independent Reproduction

Another team member must independently reproduce the existing fine-tuned DistilBERT comparator from a clean environment.

The reproducing member must record:

- environment information;
- package versions;
- exact commands;
- validation metrics;
- discrepancies from the reference result;
- reproduction conclusion.

The original reference result must not be overwritten.

## Manual Review Confirmation

Another team member should confirm the existing 32-case manual review and record the reviewer identity or confirmation in the project documentation.

Examples should not be relabeled or removed as part of this confirmation.

## Matched Multimodal Robustness Evaluation

The multimodal team must evaluate the exact same corrupted validation examples with images unchanged.

The resulting multimodal predictions and metrics are required for the final text-versus-multimodal robustness comparison.

## Cross-Model Case Review

After multimodal predictions are available, review examples where:

- multimodal remains correct while text-only fails;
- multimodal and text-only both fail.

Observed behavior should be separated from hypotheses about whether the image compensated for corrupted text.

## Pull Request Review

The final pull request must be reviewed by someone other than the author before completion.

---

# Final Text-Side Deliverables

The text-side work includes:

- runnable text training code;
- runnable text evaluation code;
- portable dataset configuration;
- formal three-seed frozen DistilBERT baseline results;
- retained fine-tuned DistilBERT comparator;
- standardized 699-row validation prediction exports;
- independent reproduction instructions;
- existing 32-case manual error review;
- reusable deterministic perturbation module;
- character deletion at 5%, 10%, and 20%;
- character substitution at 5%, 10%, and 20%;
- word deletion at 5%, 10%, and 20%;
- fixed perturbation seed and documented corruption protocol;
- clean and perturbed robustness metrics;
- per-class robustness metrics;
- robustness plots;
- prediction-level error analysis;
- canonical corrupted validation text for the multimodal team;
- multimodal handoff instructions.

The remaining external items are independent reproduction, manual-review confirmation, matched multimodal evaluation, cross-model case review, and pull-request approval.