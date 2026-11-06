"""Write blind review packets: anonymous key, texts and view-image paths only (no sample ID, label or prediction).

Rounds: A and B cover all selected samples (two independent blind annotations each); C adds a third annotation for the
13 core cases. Within each round items are ordered by SHA256("semantic_review_20261105|<round>|" + review_key) and cut
into batches of BATCH (C: 3 batches), so the two annotations of a sample come from different agents with different
batch companions.
Usage: python -I -X utf8 make_blind_packets.py --review-set <manifest/review_set_private.csv> --views <views dir>
       --out <semantic_review/blind> (must not exist)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

BATCH = 6


def order(round_name: str, key: str) -> str:
    return hashlib.sha256(f'semantic_review_20261105|{round_name}|{key}'.encode('utf-8')).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-set', type=Path, required=True)
    parser.add_argument('--views', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out, views = args.out.resolve(), args.views.resolve()
    if out.exists():
        raise FileExistsError(out)
    with args.review_set.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    items = {}
    for r in rows:
        full, model = views / f"{r['review_key']}_full.png", views / f"{r['review_key']}_model_views.png"
        if not (full.is_file() and model.is_file()):
            raise FileNotFoundError(r['review_key'])
        items[r['review_key']] = {'review_key': r['review_key'], 'image_full': str(full), 'image_model_views': str(model),
                                  'text_input': r['text_input'] if r['text_input'].strip() else '[NO_TEXT]',
                                  'text_char_substitute_20': r['text_char_substitute_20'],
                                  'char_substitute_20_truncated_at_128_tokens': r['cs20_truncated'] == 'True',
                                  'text_word_delete_30': r['text_word_delete_30']}
    core = [r['review_key'] for r in rows if 'core_case' in r['strata']]
    out.mkdir(parents=True)
    plan = {}
    for name, keys in (('A', list(items)), ('B', list(items)), ('C', core)):
        keys = sorted(keys, key=lambda k: order(name, k))
        size = BATCH if name != 'C' else -(-len(keys) // 3)
        batches = [keys[i:i + size] for i in range(0, len(keys), size)]
        plan[name] = []
        for index, batch in enumerate(batches):
            path = out / f'round_{name}_batch_{index:02d}.json'
            path.write_text(json.dumps({'round': name, 'batch': index, 'items': [items[k] for k in batch]},
                                       indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
            plan[name].append({'packet': str(path), 'keys': batch})
    (out.parent / 'manifest' / 'blind_plan.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8', newline='\n')
    print({k: len(v) for k, v in plan.items()}, 'items:', len(items), 'core:', len(core))


if __name__ == '__main__':
    main()
