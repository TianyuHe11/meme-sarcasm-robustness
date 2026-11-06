export const meta = {
  name: 'semantic-review-adjudication',
  description: 'Unblinded adjudication of flagged meme reviews: resolve annotator splits, assess label boundary, judge original case notes',
  phases: [{ title: 'Adjudicate', detail: 'one agent per packet of 4 flagged samples' }],
}

const E = (vals) => ({ type: 'string', enum: vals })
const ITEM = {
  type: 'object',
  properties: {
    review_key: { type: 'string' },
    images_viewed: { type: 'boolean' },
    final_sarcasm_3way: E(['sarcastic', 'not_sarcastic', 'ambiguous']),
    final_sarcasm_forced: { type: 'integer', enum: [0, 1] },
    final_confidence: { type: 'integer', minimum: 1, maximum: 5 },
    label_assessment: E(['consistent_clear', 'consistent_boundary', 'contestable', 'inconsistent_with_definition']),
    boundary_types: { type: 'array', items: E(['humor_vs_sarcasm', 'mocking_without_irony', 'criticism_or_hypocrisy_vs_sarcasm',
      'offensive_or_insult_vs_sarcasm', 'wholesome_or_motivational', 'needs_background_knowledge', 'ocr_or_attached_text',
      'depends_on_image', 'none']) },
    final_ocr_fidelity: E(['exact', 'minor_errors', 'major_errors', 'no_text_in_image', 'text_input_empty']),
    final_key_text_in_crop: E(['all', 'part', 'none', 'no_text_in_image']),
    final_text_alone_sufficient: E(['yes', 'partial', 'no']),
    final_occ25_key_cue_removed: E(['yes', 'partly', 'no']),
    final_cs20_meaning_preserved: E(['yes', 'partial', 'no', 'not_applicable']),
    final_wd30_meaning_preserved: E(['yes', 'partial', 'no', 'not_applicable']),
    resolution_note: { type: 'string' },
    comment_zh: { type: 'string' },
    core_original_observation_verdict: E(['agree', 'partially_agree', 'disagree', 'not_core']),
    core_comment_zh: { type: 'string' },
  },
}
ITEM.required = Object.keys(ITEM.properties)
const SCHEMA = { type: 'object', properties: { items: { type: 'array', items: ITEM } }, required: ['items'] }

const PROMPT = `You are the adjudicator of a semantic review of English internet memes (Memotion dataset, validation split) for a university course project on the robustness of sarcasm classifiers. Some memes are offensive; describe them neutrally and complete the task (research annotation, nothing is published).

This stage is UNBLINDED: each packet item now shows the dataset labels, the texts, two view images, the independent blind annotations (rounds A and B; core cases also C) and why the item was flagged. Open ONLY your packet file and the image files it lists, with the Read tool. Do not open other files, run shell commands, search the web or write files.

For EACH item:
1. Read image_full (original meme; the thin green rectangle marks the region kept by the image model's 224x224 center crop and is not part of the meme) and image_model_views (left: the 224x224 model input shown 2x; right: the same under occlusion_25, gray block = masked pixels).
2. Read the blind annotations. Where they disagree, decide the final value yourself from the images and texts; where they agree and you see no clear error, keep it.
3. Assess the dataset's binary sarcasm label against the working definition below. Never propose changing the label; only assess it:
   consistent_clear = the label clearly fits; consistent_boundary = defensible but near the boundary; contestable = reasonable annotators would pick the other label about as often; inconsistent_with_definition = under this working definition the other label clearly fits better. Remember the original annotators had no such definition, so disagreement signals boundary ambiguity, not a proven labelling error.
4. boundary_types: every reason this meme sits near the boundary (or ["none"]). The blind annotations also record mocking_or_ridicule, judged independently of irony: when a meme ridicules a target directly but without irony, use mocking_without_irony; when it is funny without targeting anyone, use humor_vs_sarcasm.
5. Core cases only (items with a core_case block): judge the original report's observation, which is quoted verbatim. agree = accurate and appropriately cautious; partially_agree = partly right, or misses / overstates something; disagree = wrong on a checkable point. Give the reason in core_comment_zh, citing what you see in the images or texts. The model predictions in core_case are there only to check that observation; do not let them influence the label assessment. For non-core items use not_core and "".

WORKING DEFINITION
- Sarcastic: irony used to mock, criticize or ridicule; the literal message differs from, often opposes, what is meant (mock praise or agreement, fake enthusiasm, ironic understatement, saying the opposite, obviously ironic exaggeration aimed at a target).
- Not sarcastic: the literal message is the intended one, even if funny or critical (puns, absurd or hyperbolic jokes such as Chuck Norris "facts", relatable observations, wholesome or motivational content, straightforward insults, plainly stated criticism or hypocrisy call-outs, plain descriptions or news).
- Mocking is a separate dimension (a meme can ridicule a target directly, without irony), and so is humor: funny does not imply sarcastic and critical does not imply sarcastic.

FIELD NOTES
- final_*: your resolved value for that blind field (ocr_fidelity: exact/minor_errors/major_errors/no_text_in_image/text_input_empty; key_text_in_crop: how much meaning-bearing printed text lies inside the 224x224 crop; text_alone_sufficient: meaning recoverable from text_input alone; occ25_key_cue_removed: does the gray block hide what is needed; cs20/wd30_meaning_preserved: meaning recoverable from the 20%-character-substituted / 30%-word-deleted text).
- resolution_note: one English sentence on how you resolved disagreements ("" if none).
- comment_zh: 1-3 short sentences in Simplified Chinese giving the semantic opinion on this sample: what the meme means, OCR/attached-text problems, the label boundary, and whether noise changes the meaning. Write plainly; keep English quotes from the meme in English.
- core_comment_zh: Simplified Chinese, 1-3 sentences.

Return exactly one entry per packet item, in packet order, with review_key copied exactly.`

const packets = args.packets
log(`${packets.length} adjudication packet(s)`)
phase('Adjudicate')
const results = await parallel(packets.map((p) => () =>
  agent(`${PROMPT}\n\nYour packet: ${p}`, { label: p.split(/[\\/]/).pop().replace('.json', ''), phase: 'Adjudicate', schema: SCHEMA })
    .then(r => ({ packet: p, items: r ? r.items : null }))))
return results
