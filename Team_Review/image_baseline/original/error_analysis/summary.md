# Error analysis: 20261001_clip_vitb32_seed42 (validation, 699 memes)

Overall error rate: 0.375

## By image shape (center crop cuts tall/wide images)

| shape | n | share_sarcastic | error_rate | mean_P_sarc |
|---|---|---|---|---|
| wide (h/w<0.8) | 232 | 0.767 | 0.388 | 0.581 |
| squareish | 360 | 0.756 | 0.372 | 0.585 |
| tall (h/w>1.25) | 107 | 0.822 | 0.355 | 0.585 |

Average share of the image CLIP keeps after cropping: 0.80 (tall images: 0.70)

## By caption length

| text_len | n | share_sarcastic | error_rate | mean_P_sarc |
|---|---|---|---|---|
| short (<=8 words) | 170 | 0.765 | 0.424 | 0.558 |
| medium (9-20) | 398 | 0.779 | 0.362 | 0.587 |
| long (>20) | 131 | 0.748 | 0.351 | 0.609 |

## By model confidence (is the model wrong less often when it is sure?)

| confidence_bin | n | share_sarcastic | error_rate | mean_P_sarc |
|---|---|---|---|---|
| unsure (0.4-0.6) | 267 | 0.738 | 0.461 | 0.508 |
| medium | 307 | 0.798 | 0.349 | 0.582 |
| sure (<0.25 or >0.75) | 125 | 0.768 | 0.256 | 0.751 |

## Observations (first pass, 2026-10-01; hypotheses to verify, not results)

1. **Center crop does cut captions, but we see no error penalty.** Several confident mistakes lose caption text outside the crop (e.g. validation_000377, _000136, _000500, _000154). Yet tall images (crop keeps 70%) have a slightly *lower* error rate (0.355) than square ones (0.372); tall images are also more often sarcastic (82%). So no measurable crop effect on this model; n = 107 tall images is small.
2. **Possible format shortcut.** Most confident true positives are "screenshot" layouts (white caption bar or tweet text above a photo: _000119, _000286, _000562, _000589), and two confident false positives share that layout (_000624, _000693). Most confident true negatives are classic bold white top/bottom "impact font" memes, and several confident false negatives are that style too (_000377, _000500, _000354, _000484). The model may be predicting from the meme *template/format* rather than meaning (shortcut learning, Block 1 p120). Testable later by labelling format and comparing error rates.
3. **Labels are subjective.** Several "not sarcastic" memes the model called sarcastic read as ironic to us (e.g. _000331, _000563, _000693), and some confident true negatives are jokes as well. Label noise caps what any model can reach and should be mentioned when comparing models.
4. **Probabilities carry information.** Error rate falls from 0.461 when the model is unsure (P between 0.4 and 0.6) to 0.256 when it is sure; but 267 of 699 memes sit in the unsure band, i.e. near a coin flip.
5. **Short captions are harder (weak hint).** Error 0.424 for <= 8 words vs 0.35-0.36 for longer captions; the gap is about 1.4 standard errors, so not reliable yet. Consistent with, but not proof of, CLIP partly reading rendered text.

Caution: groups with few memes give unreliable rates; treat these as hints, not results.