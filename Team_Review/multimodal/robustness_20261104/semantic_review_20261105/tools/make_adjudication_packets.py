"""Write unblinded adjudication packets for flagged samples (core cases, split sarcasm calls, consensus vs label, key splits).

Each item carries the dataset labels (binary + 4-level sarcasm, humor, offensive, motivational, sentiment), the texts, the
view images, all blind reviews and the reasons it was flagged. Core cases additionally carry the model behaviour from the
handoff review_cases.csv and the original report's observation, quoted verbatim from repo/docs. Non-core items get no
model predictions, so the label judgement is not anchored on model behaviour.
Usage: python -I -X utf8 make_adjudication_packets.py --reviews <semantic_review/reviews> --review-set <manifest/review_set_private.csv>
       --views <views> --handoff <handoff top> --out <semantic_review/adjudication_packets> (must not exist) [--batch 4]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

VISUAL_DOC = 'repo/docs/multimodal_visual_mlp_control.md'
TEXT_DOC = 'repo/docs/multimodal_text_robustness.md'


def visual_observations(doc: str):
    obs = {}
    for line in doc.splitlines():
        m = re.match(r'\|\s*(validation_\d{6})\s*\|\s*(\d)\s*\|\s*([\d/]+)\s*\|\s*([\d/]+)\s*\|\s*(.+?)\s*\|\s*$', line)
        if m:
            obs[m.group(1)] = (f'{VISUAL_DOC} 8-case table: image MLP clean {m.group(3)}, fusion clean {m.group(4)}; '
                               f'observation: {m.group(5)}')
    return obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews', type=Path, required=True)
    parser.add_argument('--review-set', type=Path, required=True)
    parser.add_argument('--views', type=Path, required=True)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    reviews = json.loads((args.reviews / 'blind_reviews_by_key.json').read_text(encoding='utf-8'))
    with (args.reviews / 'blind_consensus.csv').open(encoding='utf-8', newline='') as stream:
        consensus = {r['review_key']: r for r in csv.DictReader(stream)}
    with args.review_set.open(encoding='utf-8', newline='') as stream:
        rows = {r['review_key']: r for r in csv.DictReader(stream)}
    visual_doc = (args.handoff / VISUAL_DOC).read_text(encoding='utf-8')
    text_doc = (args.handoff / TEXT_DOC).read_text(encoding='utf-8')
    vis_obs = visual_observations(visual_doc)
    if len(vis_obs) != 8:
        raise ValueError(f'expected 8 visual observations, parsed {len(vis_obs)}')
    text_general = ('multimodal_text_robustness.md (behaviour cases): "这些是稳定行为子集，不是所有翻转数量。" '
                    '"删词、替换可能损坏否定词或关键内容；原标签保留用于受损输入压力测试，不保证语义仍完全相同。"')
    m = re.search(r'例如 `validation_000078`.+?因果依据。', text_doc, flags=re.S)
    text_obs = {'validation_000078': f'{TEXT_DOC}: ' + ' '.join(m.group(0).split())} if m else {}
    if not text_obs:
        raise ValueError('text observation for validation_000078 not found')
    flagged = [k for k, c in consensus.items() if c['adjudicate']]
    flagged.sort(key=lambda k: hashlib.sha256(f'semantic_review_20261105|adj|{k}'.encode()).hexdigest())
    out.mkdir(parents=True)
    items = []
    for k in flagged:
        r = rows[k]
        item = {'review_key': k, 'sample_id': r['sample_id'], 'flag_reasons': consensus[k]['adjudicate'].split(';'),
                'image_full': str(args.views.resolve() / f'{k}_full.png'),
                'image_model_views': str(args.views.resolve() / f'{k}_model_views.png'),
                'dataset_labels': {'sarcasm_binary': int(r['sarcasm_binary']), 'sarcasm_4level': r['sarcasm_4level'],
                                   'humor': r['humor'], 'offensive': r['offensive'], 'motivational': r['motivational'],
                                   'sentiment': r['sentiment']},
                'text_input': r['text_input'], 'text_char_substitute_20': r['text_char_substitute_20'],
                'text_word_delete_30': r['text_word_delete_30'],
                'blind_reviews': {name: rv for name, rv in reviews[k].items()}}
        if 'core_case' in r['strata']:
            behaviour = {key: r[key] for key in r if key.endswith('_pred')}
            item['core_case'] = {'roles': r['core_case_roles'].split(';'), 'model_predictions_seed42_43_44': behaviour,
                                 'original_observation': vis_obs.get(r['sample_id']) or text_obs.get(r['sample_id']) or text_general}
        items.append(item)
    plan = []
    for index in range(0, len(items), args.batch):
        batch = items[index:index + args.batch]
        path = out / f'adjudication_batch_{index // args.batch:02d}.json'
        path.write_text(json.dumps({'items': batch}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
        plan.append({'packet': str(path), 'keys': [i['review_key'] for i in batch]})
    (out / 'adjudication_plan.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'flagged={len(items)} packets={len(plan)} core={sum(1 for i in items if "core_case" in i)}')


if __name__ == '__main__':
    main()
