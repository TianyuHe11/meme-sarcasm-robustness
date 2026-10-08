# How to read the manual review

Open the English/Chinese workbook in `../manual_review/`; the matching images are in
`../manual_review/images/`. Both tables contain the same 32 sample IDs, reviewed by Zhihan Zhu.
The Excel versions have filtering, wrapping and highlighting; CSVs contain the same record data.

| Case type | Dataset label | Model prediction | Number in this selected review |
|---|---:|---:|---:|
| False positive (FP) | 0 | 1 | 8 |
| False negative (FN) | 1 | 0 | 8 |
| True positive (TP) | 1 | 1 | 8 |
| True negative (TN) | 0 | 0 | 8 |

0 means non-sarcastic; 1 means sarcastic. `Sarcasm probability` is the model's P(class 1),
with prediction threshold 0.5. It is not a verified probability that the model is correct.
`Initial judgment` and `Confidence` are the reviewer's interpretation and confidence;
they are separate from the dataset label and model score.

For each sample, use its ID to locate the image, read `Meme meaning`, then examine
`Important text cropped?`, `Text readable after resizing?`, `Possible reason`, and
`Specific evidence`. `Follow-up validation` records a proposed check, not an experiment
already performed. Humor, mockery and sarcasm can be ambiguous; record uncertainty.

The green boxes approximate the CLIP center crop. The `*_input_comparison.png` files for
validation_000154, validation_000377 and validation_000563 show the actual processor input.
Other legibility/crop judgments have not all been verified against a 224x224 input.

The samples were selected from the model's strong predictions, eight per category.
Do not infer dataset-wide error rates or claim cropping caused errors from this selection.
Keep original dataset labels; other members can independently review disagreements.

For the full local Validation set: FP=102, FN=159, TP=379, TN=59 (699 samples).
