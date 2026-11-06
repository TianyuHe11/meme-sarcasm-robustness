"""Near-identical captions with conflicting labels (read-only on the dataset metadata).

Captions are normalized to lowercase [a-z0-9] only (spaces, punctuation and case removed) and compared exactly; captions
shorter than MIN_LEN normalized characters are skipped. Reports groups inside validation and validation-vs-train pairs,
with the binary sarcasm label and 4-level sarcasm label of each member. No file is modified.
Usage: python -I -X utf8 near_duplicate_captions.py --data <dataset root> --out <json>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

MIN_LEN = 20


def norm(text: str) -> str:
    return re.sub(r'[^a-z0-9]', '', text.lower())


def load(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    val = load(args.data / 'validation/metadata.csv')
    train = load(args.data / 'train/metadata.csv')
    groups = defaultdict(list)
    for m in val:
        key = norm(m['text_input'])
        if len(key) >= MIN_LEN:
            groups[key].append({'sample_id': m['sample_id'], 'label': int(m['sarcasm_binary']), 'sarcasm': m['sarcasm'],
                                'image_path': m['image_path']})
    within = [v for v in groups.values() if len(v) > 1]
    train_index = defaultdict(list)
    for m in train:
        key = norm(m['text_input'])
        if len(key) >= MIN_LEN:
            train_index[key].append({'sample_id': m['sample_id'], 'label': int(m['sarcasm_binary']), 'sarcasm': m['sarcasm']})
    cross = []
    for key, members in groups.items():
        if key in train_index:
            cross.append({'validation': members, 'train': train_index[key]})
    result = {
        'normalization': 'lowercase, keep [a-z0-9] only', 'min_normalized_length': MIN_LEN,
        'validation_groups_with_same_caption': len(within),
        'validation_groups_with_conflicting_binary_label': sum(1 for v in within if len({x['label'] for x in v}) > 1),
        'validation_groups': within,
        'validation_captions_also_in_train': len(cross),
        'validation_captions_also_in_train_with_conflicting_label': sum(
            1 for c in cross if len({x['label'] for x in c['validation'] + c['train']}) > 1),
        'cross_split_groups': cross,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))
    for v in within:
        print('  within validation:', [(x['sample_id'], x['label'], x['sarcasm']) for x in v])


if __name__ == '__main__':
    main()
