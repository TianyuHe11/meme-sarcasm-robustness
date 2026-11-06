export const meta = {
  name: 'semantic-review-blind-v2',
  description: 'Blind AI semantic annotation (rubric v2: adds mocking/ridicule dimension) of 181 memes in 65 packets',
  phases: [{ title: 'Blind review', detail: 'one agent per packet of 4-6 memes; no labels or predictions given' }],
}

const E = (vals) => ({ type: 'string', enum: vals })
const STR_LIST = { type: 'array', items: { type: 'string' } }
const REVIEW = {
  type: 'object',
  properties: {
    review_key: { type: 'string' },
    images_viewed: { type: 'boolean' },
    visible_text: { type: 'string' },
    meme_meaning: { type: 'string' },
    ocr_fidelity: E(['exact', 'minor_errors', 'major_errors', 'no_text_in_image', 'text_input_empty']),
    extra_text_not_in_image: STR_LIST,
    watermark_or_ui_text: STR_LIST,
    missing_visible_text: { type: 'boolean' },
    sarcasm_3way: E(['sarcastic', 'not_sarcastic', 'ambiguous']),
    sarcasm_forced: { type: 'integer', enum: [0, 1] },
    sarcasm_confidence: { type: 'integer', minimum: 1, maximum: 5 },
    sarcasm_mechanism: E(['verbal_irony', 'mock_praise_or_agreement', 'ironic_exaggeration_ridicule', 'situational_irony_or_hypocrisy',
      'none_literal_joke', 'none_direct_statement_or_criticism', 'none_wholesome_or_motivational', 'other']),
    mocking_or_ridicule: E(['yes', 'no', 'unclear']),
    mocking_target: E(['none', 'specific_person', 'group_of_people', 'behavior_or_situation', 'self', 'media_product_or_franchise', 'other']),
    humor_present: E(['yes', 'no', 'unclear']),
    humor_type: E(['pun_wordplay', 'absurd_or_hyperbole', 'relatable_observation', 'irony', 'dark_or_offensive', 'none', 'other']),
    boundary_note: { type: 'string' },
    text_alone_sufficient: E(['yes', 'partial', 'no']),
    image_alone_sufficient: E(['yes', 'partial', 'no']),
    picture_content_needed: E(['yes', 'no']),
    key_text_in_crop: E(['all', 'part', 'none', 'no_text_in_image']),
    crop_text_legible: E(['yes', 'partly', 'no', 'not_applicable']),
    occ25_covers: { type: 'array', items: E(['main_text', 'some_text', 'face_or_person', 'key_object', 'background_only']) },
    occ25_key_cue_removed: E(['yes', 'partly', 'no']),
    cs20_readability: E(['easy', 'effortful', 'hard', 'not_applicable']),
    cs20_meaning_preserved: E(['yes', 'partial', 'no', 'not_applicable']),
    cs20_damaged_items: STR_LIST,
    wd30_meaning_preserved: E(['yes', 'partial', 'no', 'not_applicable']),
    wd30_damaged_items: STR_LIST,
    offensive_level: E(['none', 'mild', 'strong']),
    notes: { type: 'string' },
  },
}
REVIEW.required = Object.keys(REVIEW.properties)
const SCHEMA = { type: 'object', properties: { reviews: { type: 'array', items: REVIEW } }, required: ['reviews'] }

const RUBRIC = `You are one independent annotator in a blind semantic review of English internet memes (Memotion dataset, validation split) for a university course project on the robustness of sarcasm classifiers. Some memes are offensive; describe them neutrally and complete the annotation (research annotation, nothing is published).

BLINDING RULES: you are NOT given the dataset labels or any model predictions, and you must not try to find them. Open ONLY (1) your packet file and (2) the image files it lists, with the Read tool (read each image once). Do not open any other file or folder, do not run shell commands, do not search the web, do not write files.

Each packet item has: review_key, image_full, image_model_views, text_input, text_char_substitute_20, char_substitute_20_truncated_at_128_tokens, text_word_delete_30.

For EACH item:
1. Read image_full: the original meme. A thin green rectangle marks the region the image model actually sees after resizing and 224x224 center crop; the green line is not part of the meme.
2. Read image_model_views: left = the exact 224x224 view the image model receives (shown 2x); right = the same view under the occlusion_25 perturbation (the flat gray block masks 25% of the pixels).
3. Compare with text_input, the text string the model receives (the dataset's OCR/corrected-text field, never cleaned). [NO_TEXT] means the field is empty.
4. Fill every field. Judge sarcasm, mocking and humor on the original meme as a typical English-speaking internet user would read it. Use your own judgment, not what a classifier might predict.

DEFINITIONS
- Sarcastic: the meme uses irony to mock, criticize or ridicule; its literal message differs from, often opposes, what it really means: mock praise or agreement, fake enthusiasm, ironic understatement, saying the opposite of what is meant, or obviously ironic exaggeration aimed at a target.
- Not sarcastic: the literal message is the intended one, even if it is funny or critical: puns/wordplay, absurd or hyperbolic jokes (e.g. Chuck Norris "facts"), relatable observations, wholesome or motivational content, straightforward insults, direct criticism or hypocrisy call-outs stated plainly, plain descriptions or news.
- Ambiguous: reasonable annotators would split (e.g. direct criticism with an ironic edge; irony that depends on context the meme does not give).
Mocking is a separate dimension: a meme can make fun of or ridicule a target directly, without irony (then it is mocking but not sarcastic). Humor is a third, separate dimension: funny does not imply sarcastic or mocking, and critical does not imply sarcastic.

FIELDS
- images_viewed: true only if you actually opened both images of this item.
- visible_text: short transcription of the main text printed in the image (max ~40 words; "" if none).
- meme_meaning: one sentence on what the meme says or jokes about.
- ocr_fidelity: text_input vs the text printed in the image. exact = same words (ignore case, punctuation, line breaks, spacing); minor_errors = a few wrong/merged characters or words, meaning unchanged; major_errors = errors or omissions that change or obscure the meaning; no_text_in_image = the image has no printed text; text_input_empty = text_input is [NO_TEXT] although the image has text.
- extra_text_not_in_image: strings in text_input that do NOT appear in the image (web page titles, comments, captions); [] if none.
- watermark_or_ui_text: strings in text_input that ARE printed in the image but are not part of the message (site watermarks, UI text such as Like/Reply, usernames, timestamps); [] if none.
- missing_visible_text: true if meaning-bearing text printed in the image is absent from text_input.
- sarcasm_3way: sarcastic | not_sarcastic | ambiguous.  sarcasm_forced: your single best binary call under the definition above, 1 = sarcastic, 0 = not.  sarcasm_confidence: 1 (guess) to 5 (certain).
- sarcasm_mechanism: the main device (for not-sarcastic memes pick the none_* option that fits).
- mocking_or_ridicule: independent of irony, does the meme make fun of, mock, ridicule or criticize a target (a person, a group, a behaviour or situation, a product/film/franchise, or the poster themself)? yes | no | unclear.  mocking_target: the main target, or none.
- humor_present / humor_type: whether and how it is funny, independent of sarcasm.
- boundary_note: if the sarcasm call is not clear-cut, one sentence on why; otherwise "".
- text_alone_sufficient: could a reader get the intended meaning from text_input alone, without the image? yes | partial | no.
- image_alone_sufficient: from the full image alone (including its printed text), without text_input? yes | partial | no.
- picture_content_needed: is non-text visual content (faces, people, scene, objects) needed to get the point? yes | no.
- key_text_in_crop: how much of the meaning-bearing printed text lies inside the 224x224 crop (left panel): all | part | none | no_text_in_image.
- crop_text_legible: at the 224x224 resolution of the left panel, is the text inside the crop readable? yes | partly | no | not_applicable.
- occ25_covers: what the gray block hides, any of main_text, some_text, face_or_person, key_object, background_only.
- occ25_key_cue_removed: does the occlusion hide what is needed to understand the meme? yes | partly | no.
- cs20_readability: can a human still read text_char_substitute_20 (about 20% of letters/digits replaced by look-alike or keyboard-confusable characters)? easy | effortful | hard | not_applicable (no text).
- cs20_meaning_preserved: compared with text_input, is the meaning still recoverable? yes | partial | no | not_applicable.  cs20_damaged_items: corrupted words that matter (negations, names, punchline words); [] if none.
- wd30_meaning_preserved: text_word_delete_30 (about 30% of whitespace-separated words deleted) vs text_input: yes | partial | no | not_applicable.  wd30_damaged_items: important deleted words; [] if none.
- offensive_level: none | mild | strong.
- notes: anything else that matters for interpreting this item (max 2 sentences), e.g. needed background knowledge, or that the text was truncated.

Return exactly one review per packet item, in packet order, with review_key copied exactly. Keep strings concise.`

const packets = args.packets
log(`${packets.length} packet(s)`)
phase('Blind review')
const results = await parallel(packets.map((p) => () =>
  agent(`${RUBRIC}\n\nYour packet: ${p}`, { label: p.split(/[\\/]/).pop().replace('.json', ''), phase: 'Blind review', schema: SCHEMA })
    .then(r => ({ packet: p, reviews: r ? r.reviews : null }))))
const missing = results.filter(r => !r || !r.reviews).length
log(`done; packets without reviews: ${missing}`)
return results
