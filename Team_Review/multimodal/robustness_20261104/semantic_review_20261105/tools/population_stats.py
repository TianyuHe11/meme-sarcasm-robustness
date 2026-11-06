"""Objective all-699 context statistics for the semantic review (read-only).

1. Attached/web text in text_input: regex hits for domains/URLs, image-host names and social-media UI words, by class.
2. text_ocr vs text_corrected: empty OCR rate and how often the model text differs from raw OCR (normalized edit distance).
3. CLIP center crop: fraction of each image's area kept by resize(shortest_edge=224)+center crop 224, from the image group's
   condition_metadata/clean.jsonl sizes.
4. Two-class error exchange: prediction flips relative to the same seed's clean run, split by true class and direction,
   for the text-run fusion/text MLP conditions and the visual-run fusion/image MLP conditions.
Usage: python -I -X utf8 population_stats.py --full <outputs/full_20261105> --data <dataset root> --handoff <handoff top>
       --out <semantic_review/analysis/population_stats.json>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
PATTERNS = {
    'domain_or_url': r'\b[\w-]+\.(?:com|net|org|co|ly|me|tv|in|uk|io)\b|https?://|www\.',
    'image_host_or_generator': r'imgur|memegenerator|makeameme|quickmeme|imgflip|9gag|memecenter|meme ?center|memecrunch|ifunny|cheezburger|boredpanda|knowyourmeme|me\.me|memedroid',
    'social_ui_words': r'\b(?:Like|Reply|Comment|Share|Follow|Retweets?|Likes)\b',
}


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def load(folder: Path):
    preds, probs, ids, y = [], [], None, None
    for seed in SEEDS:
        rows = read_csv(folder / f'seed{seed}.csv')
        if ids is None:
            ids, y = [r['sample_id'] for r in rows], np.array([int(r['true_label']) for r in rows])
        elif [r['sample_id'] for r in rows] != ids:
            raise ValueError(folder)
        preds.append([int(r['predicted_label']) for r in rows])
        probs.append([float(r['probability_1']) for r in rows])
    return ids, y, np.array(preds), np.array(probs)


def exchange(clean, cond, y, pc, pn):
    out = []
    for s in range(3):
        a, b = clean[s], cond[s]
        out.append({'seed': SEEDS[s], 'flips_total': int((a != b).sum()), 'flip_rate': round(float((a != b).mean()), 4),
                    'flips_1_to_0': int(((a == 1) & (b == 0)).sum()), 'flips_0_to_1': int(((a == 0) & (b == 1)).sum()),
                    'class1_correct_to_wrong': int(((y == 1) & (a == 1) & (b == 0)).sum()),
                    'class1_wrong_to_correct': int(((y == 1) & (a == 0) & (b == 1)).sum()),
                    'class0_correct_to_wrong': int(((y == 0) & (a == 0) & (b == 1)).sum()),
                    'class0_wrong_to_correct': int(((y == 0) & (a == 1) & (b == 0)).sum()),
                    'predicted_0_clean': int((a == 0).sum()), 'predicted_0_condition': int((b == 0).sum()),
                    'mean_delta_p1_all': round(float((pn[s] - pc[s]).mean()), 4),
                    'mean_delta_p1_class0': round(float((pn[s] - pc[s])[y == 0].mean()), 4),
                    'mean_delta_p1_class1': round(float((pn[s] - pc[s])[y == 1].mean()), 4)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    meta = read_csv(args.data / 'validation/metadata.csv')
    labels = np.array([int(r['sarcasm_binary']) for r in meta])
    result = {'n': len(meta), 'class_counts': {'0': int((labels == 0).sum()), '1': int((labels == 1).sum())}}

    attached = {}
    for name, pattern in PATTERNS.items():
        hits = np.array([bool(re.search(pattern, r['text_input'], flags=re.IGNORECASE if name != 'social_ui_words' else 0)) for r in meta])
        attached[name] = {'all': int(hits.sum()), 'class0': int(hits[labels == 0].sum()), 'class1': int(hits[labels == 1].sum())}
    any_hit = np.array([any(re.search(p, r['text_input'], flags=re.IGNORECASE if n != 'social_ui_words' else 0)
                            for n, p in PATTERNS.items()) for r in meta])
    attached['any'] = {'all': int(any_hit.sum()), 'class0': int(any_hit[labels == 0].sum()), 'class1': int(any_hit[labels == 1].sum())}
    attached['patterns'] = PATTERNS
    attached['examples_domain_or_url'] = sorted({m.group(0).lower() for r in meta
                                                 for m in re.finditer(PATTERNS['domain_or_url'], r['text_input'], re.IGNORECASE)})[:60]
    result['attached_text_regex'] = attached

    ocr_empty = sum(1 for r in meta if not r['text_ocr'].strip())
    input_empty = sum(1 for r in meta if not r['text_input'].strip())
    same_as_corrected = sum(1 for r in meta if r['text_input'] == r['text_corrected'])
    dists = []
    for r in meta:
        a, b = r['text_ocr'].strip().lower(), r['text_corrected'].strip().lower()
        if a and b:
            dists.append(levenshtein(a, b) / max(len(a), len(b)))
    dists = np.array(dists)
    result['ocr_vs_corrected'] = {'text_ocr_empty': ocr_empty, 'text_input_empty': input_empty,
                                  'text_input_equals_text_corrected': same_as_corrected,
                                  'pairs_with_both': int(len(dists)),
                                  'normalized_edit_distance_eq_0': int((dists == 0).sum()),
                                  'normalized_edit_distance_gt_0.1': int((dists > 0.1).sum()),
                                  'normalized_edit_distance_gt_0.3': int((dists > 0.3).sum()),
                                  'median_normalized_edit_distance': round(float(np.median(dists)), 4)}

    sizes = {}
    with open(args.handoff / 'assets/image_visual_handoff/condition_metadata/clean.jsonl', encoding='utf-8') as stream:
        for line in stream:
            d = json.loads(line)
            sizes[d['sample_id']] = (int(d['original_width']), int(d['original_height']))
    kept = []
    tall = wide = 0
    for r in meta:
        w, h = sizes[r['sample_id']]
        short, long = min(w, h), max(w, h)
        kept.append(224 / int(224 * long / short))
        tall += h > w
        wide += w > h
    kept = np.array(kept)
    result['clip_center_crop'] = {'images': len(kept), 'portrait': int(tall), 'landscape': int(wide),
                                  'square': int(len(kept) - tall - wide),
                                  'kept_area_fraction_median': round(float(np.median(kept)), 4),
                                  'kept_lt_0.90': int((kept < 0.90).sum()), 'kept_lt_0.75': int((kept < 0.75).sum()),
                                  'kept_lt_0.60': int((kept < 0.60).sum()), 'kept_min': round(float(kept.min()), 4),
                                  'note': 'kept fraction = 224 / int(224*long/short): share of the long side (and of the area) inside the crop'}

    full = args.full
    swaps = {}
    for model, root in (('fusion_textrun', full / 'text/validation/predictions/fusion'),
                        ('text_mlp', full / 'text/validation/predictions/text_mlp')):
        ids, y, pc, prc = load(root / 'clean')
        for cond in ('char_substitute_05', 'char_substitute_10', 'char_substitute_20', 'char_delete_20', 'word_delete_30', 'no_text'):
            ids2, y2, pn, prn = load(root / cond)
            if ids2 != ids:
                raise ValueError(cond)
            swaps[f'{model}:{cond}'] = exchange(pc, pn, y, prc, prn)
    for model, root in (('fusion_visualrun', full / 'visual/validation/predictions'),
                        ('image_mlp', full / 'image_mlp/validation/predictions')):
        ids, y, pc, prc = load(root / 'clean')
        for cond in ('occlusion_25', 'blur_sigma4', 'gray'):
            ids2, y2, pn, prn = load(root / cond)
            if ids2 != ids:
                raise ValueError(cond)
            swaps[f'{model}:{cond}'] = exchange(pc, pn, y, prc, prn)
    result['error_exchange_vs_clean'] = swaps
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'error_exchange_vs_clean'}, indent=2, ensure_ascii=False))
    for key in ('fusion_textrun:char_substitute_20', 'text_mlp:char_substitute_20', 'fusion_textrun:word_delete_30',
                'fusion_textrun:no_text', 'fusion_visualrun:gray', 'fusion_visualrun:occlusion_25'):
        print(key, json.dumps(swaps[key]))


if __name__ == '__main__':
    main()
