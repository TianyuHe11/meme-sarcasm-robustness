# Semantic review analysis plan (fixed 2026-11-05, before any rubric-v2 blind result was read)

Only the 6 pilot annotations of `round_A_batch_00` under rubric v1 had been seen when this plan was written
(`reviews_pilot_v1/`). Rubric v1 was superseded because every class-1 pilot item was called "not sarcastic" under the strict
definition while plainly mocking a target. Rubric v2 adds `mocking_or_ridicule` / `mocking_target`, so the label boundary can be
described instead of only counted, and asks annotators to read each image once. Batch A00 was re-annotated under v2.
No v1 result enters any statistic.

## Sample (manifest/selection_summary.json; tools/select_review_samples.py)

181 unique validation samples:
- 13 core cases (8 visual + 6 text rows, 5 unique text IDs);
- every member of the behaviour populations that the handoff analyzers define:
  - visual: clean fusion helps 4 / hurts 12, occlusion_25 rescue 8, gray class-0 loss 40;
  - text: char_substitute_20 breaks 28 / corrects 14, word_delete_30 breaks 3 / corrects 1, no_text breaks 40 / corrects 15;
- a base-rate sample of 30 per class, ranked by SHA256(salt, id).

Strata overlap. Every count was checked against the handoff documentation before selection.

## Blind stage (protocol/blind_review_workflow_rubric_v2.js)

- Rounds A and B annotate all 181 samples; round C adds a third annotation for the 13 core cases.
- Annotators see only an anonymous key, `text_input`, the two perturbed texts and two rendered views. They never see the sample ID, label or prediction.
- Blinding is by instruction plus anonymisation: annotators could technically open other files, so `toolsUsed` and the transcripts are checked afterwards.

## Adjudication triggers (tools/collect_blind_reviews.py)

A sample goes to adjudication if any of these holds:
- it is a core case;
- the sarcasm_forced votes are split;
- the blind consensus differs from the dataset binary label;
- A and B split on a key field — ocr_fidelity is major/empty, key_text_in_crop is part/none, cs20 or wd30 meaning is partial/no, occlusion removed the key cue (yes/partly), or text alone is not enough (partial/no).

The adjudicator is unblinded to the labels. Model predictions and the original report's quoted observation are shown only for core cases.

## Final-value rules (tools/analyze_semantic_review.py docstring)

- **Adjudicated samples:** the adjudicator's values.
- **All other samples:** the agreed blind values. label_assessment is `consistent_clear` if every blind confidence is ≥ 4, otherwise `consistent_boundary`.
- **List fields:** the union over rounds.

## Questions and pre-specified analyses

Proportions get Wilson 95% intervals. Base-sample estimates are reported per class. Any all-class estimate is reweighted to the
validation prevalence (161 class 0 / 538 class 1).

- **Q1 label boundary (base sample).** Share of labels the final call agrees with, per class, plus the label_assessment and boundary_types distributions. Which reading tracks the dataset label best — strict sarcasm, mocking_or_ridicule or humor_present? Report P(label=1 | reading yes) and P(label=1 | reading no) for each.
- **Q2 two-class error exchange under char_substitute_20.** Class make-up of the 28 breaks and 14 corrects. Share whose perturbed text keeps its meaning for a human (`cs20_meaning_preserved = yes`), compared with the base sample. If most flipped items stay readable, the flips reflect model fragility rather than meaning change. Complemented by the all-699 flip-direction counts (analysis/population_stats.json).
- **Q3 word_delete_30.** Share of the base sample whose meaning is preserved, and the 4 flipped items case by case.
- **Q4 no_text (40 breaks / 15 corrects).** text_alone_sufficient, image_alone_sufficient, key_text_in_crop and crop_text_legible. Does the 224×224 image the encoder sees still carry the caption?
- **Q5 gray class-0 losses (40).** text_alone_sufficient, and the final non-sarcastic reading from text plus image. Could a text fallback, in principle, recover the non-sarcastic reading?
- **Q6 occlusion_25.** occ25_covers and occ25_key_cue_removed in the 8 rescue cases and the base sample.
- **Q7 clean fusion helps/hurts (16).** label_assessment and boundary types. No causal claims.
- **Q8 OCR and attached text (base sample).** ocr_fidelity, extra text not in the image, watermark/UI text, missing visible text. Read together with the all-699 regex statistics.
- **Q9 in-image text and center crop (base sample).** key_text_in_crop. Read together with the all-699 crop geometry.
- **Q10 core cases.** Per-case semantic opinion and a verdict on the original observation (agree / partially agree / disagree). Each core image is also checked by the main session.

## Agreement

- Cohen's kappa between rounds A and B for sarcasm_forced and sarcasm_3way; raw agreement for the other fields.
- All annotators are instances of the same AI model, so agreement overstates human inter-annotator agreement.

## Not done

- No label or data change.
- No new model inference.
- No claim of human confirmation: the human confirmation column stays `pending`.
