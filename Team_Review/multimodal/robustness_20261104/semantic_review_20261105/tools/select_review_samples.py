"""Select the semantic-review sample set (read-only) and write the private review manifest.

Behaviour populations replicate the handoff analyzers exactly:
  repo/scripts/analyze_image_mlp_control.py:143-148 (visual) and repo/scripts/analyze_text_robustness.py:142-146 (text),
computed from the fresh full run outputs/full_20261105 (labels identical to the reference; see the reproduction record).
Additional strata are fixed here before any image or text is looked at:
  * base-rate sample: per class, the first BASE_PER_CLASS sample IDs ranked by SHA256("semantic_review_20261105\\0base\\0" + id)
  * gray class-0 losses: the whole population (40 IDs). A first run sampled GRAY_SAMPLE=20 of them; after seeing only the
    population count (no image or text), the rule was changed to review all 40 (log 01a kept).
Nothing is written into the dataset, the handoff or the reproduction outputs.
Usage: python -I -X utf8 select_review_samples.py --full <outputs/full_20261105> --data <MMSoc_Memotion_exported>
       --handoff <handoff top> --out <semantic_review/manifest>   (out must not exist)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
SALT = 'semantic_review_20261105'
BASE_PER_CLASS = 30
GRAY_SAMPLE = None  # None = whole population ([:None] keeps all)
EXPECTED = {'V_clean_fusion_helps': 4, 'V_clean_fusion_hurts': 12, 'V_occ25_rescue': 8,
            'T_cs20_breaks': 28, 'T_cs20_corrects': 14, 'T_wd30_breaks': 3, 'T_wd30_corrects': 1,
            'T_notext_breaks': 40, 'T_notext_corrects': 15}


def rank_key(tag: str, sample_id: str) -> str:
    return hashlib.sha256(f'{SALT}\0{tag}\0{sample_id}'.encode('utf-8')).hexdigest()


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_group(folder: Path):
    ids, labels, preds, probs = None, None, [], []
    for seed in SEEDS:
        rows = read_csv(folder / f'seed{seed}.csv')
        these = [r['sample_id'] for r in rows]
        y = np.array([int(r['true_label']) for r in rows])
        if ids is None:
            ids, labels = these, y
        elif these != ids or not np.array_equal(y, labels):
            raise ValueError(f'ID/label mismatch in {folder}')
        p = np.array([float(r['probability_1']) for r in rows])
        yhat = np.array([int(r['predicted_label']) for r in rows])
        if not np.array_equal(yhat, (p >= 0.5).astype(int)):
            raise ValueError(f'threshold rule violated in {folder}')
        preds.append(yhat)
        probs.append(p)
    return ids, labels, np.stack(preds), np.stack(probs)


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as stream:
        return {json.loads(line)['sample_id']: json.loads(line) for line in stream if line.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    full, data, handoff, out = (p.resolve() for p in (args.full, args.data, args.handoff, args.out))
    if out.exists():
        raise FileExistsError(out)

    groups = {}
    for cond in ('clean', 'occlusion_25', 'gray'):
        groups['vf', cond] = load_group(full / 'visual/validation/predictions' / cond)
        groups['im', cond] = load_group(full / 'image_mlp/validation/predictions' / cond)
    for cond in ('clean', 'char_substitute_20', 'word_delete_30', 'no_text'):
        groups['tf', cond] = load_group(full / 'text/validation/predictions/fusion' / cond)
        groups['tm', cond] = load_group(full / 'text/validation/predictions/text_mlp' / cond)
    ids, y = groups['vf', 'clean'][0], groups['vf', 'clean'][1]
    for key, (these, labels, _, _) in groups.items():
        if these != ids or not np.array_equal(labels, y):
            raise ValueError(f'{key} not aligned with the visual clean run')
    if len(ids) != 699 or int((y == 0).sum()) != 161:
        raise ValueError('unexpected validation size/class balance')

    pred = {k: v[2] for k, v in groups.items()}
    prob = {k: v[3] for k, v in groups.items()}
    fa, ia = pred['vf', 'clean'] == y, pred['im', 'clean'] == y
    pops = {
        'V_clean_fusion_helps': (~ia).all(0) & fa.all(0),
        'V_clean_fusion_hurts': ia.all(0) & (~fa).all(0),
        'V_occ25_rescue': (~fa).all(0) & (pred['vf', 'occlusion_25'] == y).all(0),
        'V_gray_class0_loss': (y == 0) & (fa.sum(0) >= 2) & (pred['vf', 'gray'] == 1).all(0),
    }
    tclean = pred['tf', 'clean'] == y
    for short, cond in (('cs20', 'char_substitute_20'), ('wd30', 'word_delete_30'), ('notext', 'no_text')):
        after = pred['tf', cond] == y
        pops[f'T_{short}_breaks'] = tclean.all(0) & (~after).all(0)
        pops[f'T_{short}_corrects'] = (~tclean).all(0) & after.all(0)
    counts = {k: int(v.sum()) for k, v in pops.items()}
    for k, expected in EXPECTED.items():
        if counts[k] != expected:
            raise ValueError(f'{k}: {counts[k]} != documented {expected}')

    review_root = handoff / 'repo/Team_Review/multimodal/robustness_20261104/results'
    core_visual = read_csv(review_root / 'image_mlp/analysis/review_cases.csv')
    core_text = read_csv(review_root / 'text/analysis/review_cases.csv')
    index = {sid: i for i, sid in enumerate(ids)}
    vis_map = {'clean_fusion_helps_all_3_seeds': 'V_clean_fusion_helps', 'clean_fusion_hurts_all_3_seeds': 'V_clean_fusion_hurts',
               'occlusion25_rescue_all_3_seeds': 'V_occ25_rescue', 'gray_loses_class0_clean_majority_correct': 'V_gray_class0_loss'}
    core = {}
    for row in core_visual:
        pop = vis_map[row['category']]
        if not pops[pop][index[row['sample_id']]]:
            raise ValueError(f"core case {row['sample_id']} not in {pop}")
        core.setdefault(row['sample_id'], []).append(f"visual:{row['category']}")
    text_map = {'char_substitute_20': 'cs20', 'word_delete_30': 'wd30', 'no_text': 'notext'}
    for row in core_text:
        pop = f"T_{text_map[row['condition']]}_{row['outcome'].split('_')[0]}"
        if not pops[pop][index[row['sample_id']]]:
            raise ValueError(f"core case {row['sample_id']} not in {pop}")
        if int(row['population_count']) != counts[pop]:
            raise ValueError(f'population_count mismatch for {pop}')
        core.setdefault(row['sample_id'], []).append(f"text:{row['condition']}:{row['outcome']}")

    strata = {sid: set() for sid in ids}
    for sid in core:
        strata[sid].add('core_case')
    for name, mask in pops.items():
        if name == 'V_gray_class0_loss':
            members = [ids[i] for i in np.flatnonzero(mask)]
            chosen = sorted((s for s in members if s not in core), key=lambda s: rank_key('gray0', s))[:GRAY_SAMPLE]
            for s in chosen + [s for s in members if s in core]:
                strata[s].add('pop:V_gray_class0_loss')
        else:
            for i in np.flatnonzero(mask):
                strata[ids[i]].add(f'pop:{name}')
    for label in (0, 1):
        members = [ids[i] for i in np.flatnonzero(y == label)]
        for s in sorted(members, key=lambda s: rank_key('base', s))[:BASE_PER_CLASS]:
            strata[s].add(f'base_class{label}')
    selected = [sid for sid in ids if strata[sid]]

    meta = {r['sample_id']: r for r in read_csv(data / 'validation/metadata.csv')}
    texts = {cond: read_jsonl(full / f'text/validation/texts/{cond}.jsonl') for cond in ('clean', 'char_substitute_20', 'word_delete_30')}
    occ = read_jsonl(handoff / 'assets/image_visual_handoff/condition_metadata/occlusion_25.jsonl')
    clean_meta = read_jsonl(handoff / 'assets/image_visual_handoff/condition_metadata/clean.jsonl')

    out.mkdir(parents=True)
    rows = []
    for sid in selected:
        i, m = index[sid], meta[sid]
        image = data / 'validation' / m['image_path']
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest != clean_meta[sid]['source_image_sha256'] or digest != occ[sid]['source_image_sha256']:
            raise ValueError(f'image hash mismatch for {sid}')
        if texts['clean'][sid]['original_text'] != m['text_input'] and m['text_input'].strip():
            raise ValueError(f'text_input mismatch for {sid}')
        row = {'sample_id': sid, 'review_key': 'SR-' + rank_key('key', sid)[:6].upper(),
               'strata': ';'.join(sorted(strata[sid])), 'core_case_roles': ';'.join(core.get(sid, [])),
               'sarcasm_binary': int(y[i]), 'sarcasm_4level': m['sarcasm'], 'humor': m['humor'], 'offensive': m['offensive'],
               'motivational': m['motivational'], 'sentiment': m['sentiment'],
               'text_input': m['text_input'], 'text_ocr': m['text_ocr'], 'text_corrected': m['text_corrected'],
               'text_char_substitute_20': texts['char_substitute_20'][sid]['perturbed_text'],
               'cs20_truncated': texts['char_substitute_20'][sid]['truncated'],
               'text_word_delete_30': texts['word_delete_30'][sid]['perturbed_text'],
               'image_relpath': f"validation/{m['image_path']}", 'image_sha256': digest,
               'original_width': clean_meta[sid]['original_width'], 'original_height': clean_meta[sid]['original_height'],
               'occ25_bbox': json.dumps(occ[sid]['bbox']), 'occ25_full_rows': occ[sid]['full_rows'],
               'occ25_partial_row_pixels': occ[sid]['partial_row_pixels']}
        for key, label in (('vf', 'fusion_visualrun'), ('im', 'image_mlp')):
            for cond in ('clean', 'occlusion_25', 'gray'):
                row[f'{label}_{cond}_pred'] = '/'.join(str(v) for v in pred[key, cond][:, i])
                row[f'{label}_{cond}_mean_p1'] = round(float(prob[key, cond][:, i].mean()), 6)
        for key, label in (('tf', 'fusion_textrun'), ('tm', 'text_mlp')):
            for cond in ('clean', 'char_substitute_20', 'word_delete_30', 'no_text'):
                row[f'{label}_{cond}_pred'] = '/'.join(str(v) for v in pred[key, cond][:, i])
                row[f'{label}_{cond}_mean_p1'] = round(float(prob[key, cond][:, i].mean()), 6)
        rows.append(row)
    keys = [r['review_key'] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('review_key collision')
    with (out / 'review_set_private.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'population_counts_all_699': counts, 'selected_unique': len(selected),
               'core_unique': len(core), 'per_stratum_selected': {}, 'class_balance_selected':
               {str(k): int(sum(1 for r in rows if r['sarcasm_binary'] == k)) for k in (0, 1)},
               'rules': {'salt': SALT, 'base_per_class': BASE_PER_CLASS, 'gray_sample': GRAY_SAMPLE}}
    for r in rows:
        for s in r['strata'].split(';'):
            summary['per_stratum_selected'][s] = summary['per_stratum_selected'].get(s, 0) + 1
    (out / 'selection_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
