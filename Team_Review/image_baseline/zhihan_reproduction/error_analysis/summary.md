# Error analysis: 20261001_clip_vitb32_seed42_zhihan_rtx3080 (validation, 699 memes)

Overall error rate: 0.373

## By image shape (center crop cuts tall/wide images)

| shape | n | share_sarcastic | error_rate | mean_P_sarc |
|---|---|---|---|---|
| wide (h/w<0.8) | 232 | 0.767 | 0.388 | 0.582 |
| squareish | 360 | 0.756 | 0.369 | 0.585 |
| tall (h/w>1.25) | 107 | 0.822 | 0.355 | 0.586 |

Average share of the image CLIP keeps after cropping: 0.80 (tall images: 0.70)

## By caption length

| text_len | n | share_sarcastic | error_rate | mean_P_sarc |
|---|---|---|---|---|
| short (<=8 words) | 170 | 0.765 | 0.424 | 0.558 |
| medium (9-20) | 398 | 0.779 | 0.359 | 0.587 |
| long (>20) | 131 | 0.748 | 0.351 | 0.61 |

## By model confidence (is the model wrong less often when it is sure?)

| confidence_bin | n | share_sarcastic | error_rate | mean_P_sarc |
|---|---|---|---|---|
| unsure (0.4-0.6) | 267 | 0.738 | 0.457 | 0.508 |
| medium | 306 | 0.797 | 0.35 | 0.582 |
| sure (<0.25 or >0.75) | 126 | 0.77 | 0.254 | 0.751 |

## My observations (fill in after looking at the four PNGs)

1. 
2. 
3. 

Caution: groups with few memes give unreliable rates; treat these as hints, not results.