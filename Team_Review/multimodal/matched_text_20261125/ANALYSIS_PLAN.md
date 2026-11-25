# Fixed analysis plan — 25 November 2026

Written before the full matched-input inference run. This is a validation analysis,
not a new training experiment or a claim of preregistration before all earlier results.

- Reuse six frozen reference heads: fusion and capacity-control text MLP, seeds 42/43/44.
- Consume all 6,291 text-team strings verbatim from commit 3a49aa86b21df06dbfb69a9418806a55d242e044.
  Three operations × rates 5/10/20%, perturbation seed 2026, same 699 validation IDs.
- Verify hashes, ID/label/text alignment, clean feature tolerance 1e-4, zero clean
  label differences and maximum probability difference ≤1e-4 before noisy inference.
- No retraining, model/threshold selection, new encoders, label changes, or Test scoring.
- Report macro-F1, accuracy, class-specific F1, ROC-AUC, prediction flips and confidence
  changes; show counts of unchanged raw strings and unchanged truncated token inputs.
- Primary comparisons: clean fusion vs text MLP and image MLP; fusion vs text MLP
  under the three image-blur levels (text stays clean); matched text-noise curves.
- Reuse original image-perturbation predictions; label these as archived inference,
  not new image extraction. Formal text team's clean frozen results have three seeds;
  its robustness results and fine-tuned reference have only seed 42. Compare those
  noisy predictions with fusion seed 42 separately, never present them as three seeds.
- Paired bootstrap: 4,000 ordinary sample resamples, RNG seed 20261125; same sampled
  IDs across models, conditions and training seeds. Average each fixed checkpoint's
  macro-F1, not pooled predictions or a majority-vote ensemble. Report percentile 95% CIs
  and sample SD across training seeds separately. These are conditional validation CIs,
  exclude retraining/noise-realization uncertainty, are not multiplicity-corrected,
  and do not establish held-out Test significance or generalization.
- Cases illustrate observed errors and prediction changes; selection is descriptive,
  not population evidence or proof of a semantic causal mechanism. Inspect real images
  and exact text, keep dataset labels, and leave named human confirmation pending.
- Package runnable code, small evidence tables, figures, and reviewer instructions;
  keep dataset, pretrained encoder and intermediate feature tensors local/external.
