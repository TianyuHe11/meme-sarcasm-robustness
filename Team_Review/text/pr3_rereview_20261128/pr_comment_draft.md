Re-review of `4365ddf` against `3a49aa8`, covering the three earlier comments. All three are resolved, and I found no blocking issues.

**Code and documentation changes (read in the diff)**

- **`[NO_TEXT]`**: `perturb_text` now validates the perturbation name and rate, normalizes missing or blank input to `[NO_TEXT]`, and returns the placeholder unchanged before any RNG is created. `tests/test_text_perturbations.py` adds assertions for missing inputs, determinism under a disturbed global RNG, and empty results.
- **Unchanged examples**: the robustness and error summaries add `n_unchanged` and `unchanged_fraction`, and the error analysis adds a per-sample `text_unchanged`. The protocol JSON defines "unchanged" as exact string equality and states that these examples stay in all metrics.
- **Experiment metadata**: the 20 per-condition prediction CSVs, both summaries and the error analysis now carry `model_name`, `split`, `seed`, `run_id`, `encoder_mode`, `condition`, `perturbation`, `rate` and `perturbation_seed`. The clean condition is `perturbation=none, rate=0.0`.

**Checks on the committed artifacts**

I checked the committed artifacts with a standard-library script that reads both pinned commits through `git show`, without retraining or inference. All 13 check groups passed (Python 3.12.4).

- **Shared corrupted CSV**: byte-identical to `3a49aa8`. It has 9 conditions × 699 unique IDs with consistent labels, and all 6,291 texts regenerate exactly with the recorded seed 2026.
- **`[NO_TEXT]`**: the placeholder stays unchanged for 6 missing, blank and placeholder inputs × 3 perturbations × rates of 5/10/20/100%.
- **Prediction CSVs** (both models):
  - exactly clean plus 9 conditions, each with 699 unique IDs aligned to the shared CSV;
  - labels in {0, 1} and finite probabilities in [0, 1];
  - `predicted_label` follows `probability_1 >= 0.5`;
  - metadata matches the run configs and README run IDs.
- **Robustness summaries**:
  - Macro-F1, accuracy and class 0/1 precision, recall and F1 recompute from the predictions (max difference 2.2e-16);
  - degradation equals clean − perturbed;
  - `n_unchanged` matches the shared CSV (word deletion 256/53/9; character perturbations 8/1/0).
- **Compared with `3a49aa8`**: all 9 summary metrics × 10 conditions are exactly equal. Across 6,291 rows per model in the error analysis, the following are identical with 0 differences:
  - true labels;
  - clean and perturbed predictions;
  - probabilities, which are exactly equal as parsed floats;
  - correctness flags;
  - `change_type`;
  - original and perturbed text.
- **Error analysis and summaries**:
  - correctness flags, `change_type`, `probability_change` and `text_unchanged` re-derive for every row;
  - probabilities agree with the new prediction CSVs within a 1e-12 tolerance (max absolute difference 1.11e-16);
  - the four change-type counts match the re-derived rows and are unchanged from `3a49aa8`;
  - the new `n_unchanged` counts match the shared CSV and agree between the robustness and error summaries.
- **Tests**: `tests/test_text_perturbations.py` at `4365ddf` passes all three tests.

The label reference is the committed shared CSV; this did not re-verify labels against the raw dataset.

**Non-blocking**

- `Team_Review/README.md` still references `src/train.py` / `src/evaluate.py`; the code now lives in `src/text/`. Low priority.

The checks were written and run with AI-agent assistance.
