# Current image-group status — documentation reviewed October 7, 2026

Read this page for the current state. Earlier audit reports remain historical evidence.

| Item | Current status |
|---|---|
| Image baseline | Frozen CLIP ViT-B/32 at 3d74acf, 768-d pooler_output, linear head, seed 42, threshold 0.5. |
| Independent reproduction | Completed by Zhihan Zhu on RTX 3080. Macro-F1 0.527606 vs original 0.526579; difference 0.001027 is within 0.01. |
| Four code defects | Fixed: output overwrites, cache corruption/incompleteness, failure exit propagation, and probability rounding. |
| Verification | 15 regression tests, 9 real CLI checks and all 11 full-reproduction steps passed. |
| Checkpoint reload | All 699 predictions and probabilities are byte-identical to the new training output on the tested machine. |
| Manual review | 32 selected Validation samples; English/Chinese XLSX and CSV; reviewer Zhihan Zhu. |
| Test split | Inspected for dataset integrity, never scored by the recorded experiments. |
| Multimodal interface | Image implementation confirmed; the retained multimodal implementation uses first-token text pooling, separate L2 normalization and [text,image] concatenation (decision D13). |
| External sharing | Selected files and small classifier heads are integrated into this repository. The image checks do not establish external receipt or other teammates' deliverables. |

The confusion matrix for the local/new run is [[59,102],[159,379]]. Accuracy is 0.626609;
Macro-F1 is the selection metric. The always-sarcastic baseline has Macro-F1 about 0.4349
and higher Accuracy about 0.7697 because classes are imbalanced. These are different metrics.

The manual-review categories TP/TN describe agreement with the dataset, not an independent
human judgment. Human disagreements do not change labels or the reported evaluation.
Crop-related explanations are hypotheses, not demonstrated causes; the selected 32 samples
are not a representative error-rate estimate.

## Reading route

- [Manual-review guide, English](Manual_Review_Guide_English.md)
- [Actual code-fix evidence](../code_fixes/Code_Fixes_Verification.md)
- [Portable project commands](../../README.md)
- [Multimodal interface, English](../../docs/Multimodal_Interface_English.md)

This image handoff is integrated with the repository's existing multimodal implementation
and recorded forward smoke test. Full multimodal training/evaluation is still pending;
image checks do not establish work completed on other members' machines.
