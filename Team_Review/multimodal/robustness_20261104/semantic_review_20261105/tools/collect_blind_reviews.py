"""Collect blind-review agent outputs from workflow journals, validate coverage, compute agreement, flag adjudication.

Reads JSON lists of {packet, reviews} extracted from the blind-review workflow journals (agent return values; a later
file overrides an earlier one for the same packet), and checks: every packet returns exactly its keys in packet order, images_viewed is true, every sample has
rounds A and B (core cases also C). Agreement between rounds A and B: Cohen's kappa for sarcasm_forced, raw agreement
for the other categorical fields. Adjudication is flagged when the sarcasm call is split, when the blind consensus
disagrees with the dataset label, for every core case, and when key objective fields disagree.
Usage: python -I -X utf8 collect_blind_reviews.py --results <blind_raw_*.json> [...] --plan <manifest/blind_plan.json>
       --review-set <manifest/review_set_private.csv> --out <semantic_review/reviews> (must not exist)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

FIELDS = ['sarcasm_3way', 'sarcasm_forced', 'ocr_fidelity', 'key_text_in_crop', 'crop_text_legible', 'text_alone_sufficient',
          'image_alone_sufficient', 'picture_content_needed', 'occ25_key_cue_removed', 'cs20_readability',
          'cs20_meaning_preserved', 'wd30_meaning_preserved', 'humor_present', 'offensive_level', 'missing_visible_text',
          'mocking_or_ridicule', 'mocking_target']


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float('nan')
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+', required=True, help='JSON files: [{packet, reviews}] lists')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--review-set', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    packet_round = {Path(b['packet']).name: (name, b['keys']) for name, batches in plan.items() for b in batches}
    by_packet = {}
    for path in args.results:
        for entry in json.loads(path.read_text(encoding='utf-8')):
            if entry and entry.get('reviews'):
                by_packet[Path(entry['packet']).name] = entry['reviews']
    missing = sorted(set(packet_round) - set(by_packet))
    with args.review_set.open(encoding='utf-8', newline='') as stream:
        rows = {r['review_key']: r for r in csv.DictReader(stream)}
    problems, reviews = [], {}
    for packet, (round_name, keys) in packet_round.items():
        got = by_packet.get(packet)
        if got is None:
            continue
        got_keys = [r['review_key'] for r in got]
        if got_keys != keys:
            problems.append(f'{packet}: keys {got_keys} != {keys}')
        for r in got:
            if not r.get('images_viewed'):
                problems.append(f"{packet}: {r['review_key']} images_viewed false")
            reviews.setdefault(r['review_key'], {})[round_name] = r
    incomplete = [k for k, r in rows.items() if 'A' not in reviews.get(k, {}) or 'B' not in reviews.get(k, {})
                  or ('core_case' in r['strata'] and 'C' not in reviews.get(k, {}))]
    complete = [k for k in rows if k not in incomplete]
    agreement = {}
    for field in FIELDS:
        a = [str(reviews[k]['A'][field]) for k in complete]
        b = [str(reviews[k]['B'][field]) for k in complete]
        agreement[field] = {'n': len(a), 'raw_agreement': round(sum(x == y for x, y in zip(a, b)) / max(1, len(a)), 4)}
        if field in ('sarcasm_forced', 'sarcasm_3way'):
            agreement[field]['cohen_kappa'] = round(kappa(a, b), 4)
    flags, table = {}, []
    for k in complete:
        r, rv = rows[k], reviews[k]
        votes = [rv[x]['sarcasm_forced'] for x in ('A', 'B', 'C') if x in rv]
        counts = Counter(votes)
        consensus = counts.most_common(1)[0][0] if len(counts) == 1 or counts.most_common(1)[0][1] > len(votes) / 2 else None
        gold = int(r['sarcasm_binary'])
        reasons = []
        if 'core_case' in r['strata']:
            reasons.append('core_case')
        if len(set(votes)) > 1:
            reasons.append('sarcasm_split')
        if consensus is not None and consensus != gold:
            reasons.append('consensus_differs_from_label')
        for field, severe in (('ocr_fidelity', {'major_errors', 'text_input_empty'}), ('key_text_in_crop', {'part', 'none'}),
                              ('cs20_meaning_preserved', {'partial', 'no'}), ('wd30_meaning_preserved', {'partial', 'no'}),
                              ('occ25_key_cue_removed', {'yes', 'partly'}), ('text_alone_sufficient', {'partial', 'no'})):
            marks = {rv[x][field] in severe for x in ('A', 'B') if x in rv}
            if len(marks) > 1:
                reasons.append(f'split:{field}')
        flags[k] = reasons
        table.append({'review_key': k, 'sample_id': r['sample_id'], 'strata': r['strata'], 'label': gold,
                      'votes': '/'.join(str(v) for v in votes), 'consensus': '' if consensus is None else consensus,
                      'three_way': '/'.join(rv[x]['sarcasm_3way'] for x in ('A', 'B', 'C') if x in rv),
                      'adjudicate': ';'.join(reasons)})
    args.out.mkdir(parents=True)
    (args.out / 'blind_reviews_by_key.json').write_text(json.dumps(reviews, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    with (args.out / 'blind_consensus.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]) if table else ['review_key'])
        writer.writeheader()
        writer.writerows(table)
    summary = {'packets_planned': len(packet_round), 'packets_returned': len(by_packet), 'packets_missing': missing,
               'problems': problems, 'samples': len(rows), 'complete': len(complete), 'incomplete': incomplete,
               'agreement_A_vs_B': agreement,
               'to_adjudicate': sum(1 for v in flags.values() if v),
               'adjudication_reasons': dict(Counter(x.split(':')[0] if x.startswith('split') else x for v in flags.values() for x in v)),
               'split_fields': dict(Counter(x for v in flags.values() for x in v if x.startswith('split:')))}
    (args.out / 'blind_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
