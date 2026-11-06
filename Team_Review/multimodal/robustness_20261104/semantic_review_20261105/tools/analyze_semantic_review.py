"""Merge blind reviews and adjudication into final per-sample records and stratum summaries (read-only on inputs).

Final value rules (fixed before adjudication results were read):
  * adjudicated samples: the adjudicator's final_* fields, label_assessment and boundary_types;
  * non-adjudicated samples (all blind rounds agree on the sarcasm call, it equals the dataset label, no key-field split):
    the agreed blind values; label_assessment = 'consistent_clear' only if every blind confidence >= 4, otherwise
    'consistent_boundary'; boundary_types from the blind boundary notes are not inferred (left empty).
  * list fields (extra_text_not_in_image, watermark_or_ui_text, occ25_covers) are the union over blind rounds;
    missing_visible_text is true if any round marked it.
Proportions carry Wilson 95% intervals. Strata overlap (a sample can be in several), so stratum rows do not add up.
Usage: python -I -X utf8 analyze_semantic_review.py --review-set <manifest/review_set_private.csv> --reviews <reviews dir>
       --adjudication <adjudication_raw.json> [...] --out <semantic_review/analysis/final> (must not exist)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

BLIND_FIELDS = ['ocr_fidelity', 'key_text_in_crop', 'text_alone_sufficient', 'occ25_key_cue_removed',
                'cs20_meaning_preserved', 'wd30_meaning_preserved']
BEHAVIOUR = ['fusion_visualrun_clean_pred', 'image_mlp_clean_pred', 'fusion_visualrun_occlusion_25_pred',
             'fusion_visualrun_gray_pred', 'text_mlp_clean_pred', 'fusion_textrun_char_substitute_20_pred',
             'fusion_textrun_word_delete_30_pred', 'fusion_textrun_no_text_pred']  # seeds 42/43/44, from the fresh full run
MAJORITY_FIELDS = ['crop_text_legible', 'image_alone_sufficient', 'picture_content_needed', 'cs20_readability',
                   'humor_present', 'offensive_level', 'mocking_or_ridicule', 'mocking_target']


def wilson(k: int, n: int):
    if n == 0:
        return None
    p, z = k / n, 1.959964
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(k / n, 4), round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def majority(values):
    counts = Counter(values).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return 'split:' + '|'.join(sorted(v for v, c in counts if c == counts[0][1]))
    return counts[0][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-set', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, required=True)
    parser.add_argument('--adjudication', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with args.review_set.open(encoding='utf-8', newline='') as stream:
        rows = {r['review_key']: r for r in csv.DictReader(stream)}
    blind = json.loads((args.reviews / 'blind_reviews_by_key.json').read_text(encoding='utf-8'))
    with (args.reviews / 'blind_consensus.csv').open(encoding='utf-8', newline='') as stream:
        consensus = {r['review_key']: r for r in csv.DictReader(stream)}
    adjudicated = {}
    for path in args.adjudication:
        for entry in json.loads(path.read_text(encoding='utf-8')):
            for item in (entry or {}).get('items') or []:
                adjudicated[item['review_key']] = item
    flagged = {k for k, c in consensus.items() if c['adjudicate']}
    missing = sorted(flagged - set(adjudicated))
    if missing:
        raise ValueError(f'flagged but not adjudicated: {missing}')
    records = []
    for k, r in rows.items():
        rv = blind[k]
        rounds = [x for x in ('A', 'B', 'C') if x in rv]
        rec = {'sample_id': r['sample_id'], 'review_key': k, 'strata': r['strata'], 'core_case_roles': r['core_case_roles'],
               'label_binary': int(r['sarcasm_binary']), 'label_sarcasm_4level': r['sarcasm_4level'], 'label_humor': r['humor'],
               'label_offensive': r['offensive'],
               'blind_votes': '/'.join(str(rv[x]['sarcasm_forced']) for x in rounds),
               'blind_3way': '/'.join(rv[x]['sarcasm_3way'] for x in rounds),
               'blind_confidence': '/'.join(str(rv[x]['sarcasm_confidence']) for x in rounds),
               'meme_meaning_A': rv['A']['meme_meaning'], 'visible_text_A': rv['A']['visible_text']}
        for col in BEHAVIOUR:
            rec[col] = r[col]
        if k in adjudicated:
            a = adjudicated[k]
            rec.update(source='adjudicated', final_sarcasm_3way=a['final_sarcasm_3way'], final_sarcasm=a['final_sarcasm_forced'],
                       label_assessment=a['label_assessment'], boundary_types=';'.join(a['boundary_types']),
                       comment_zh=a['comment_zh'], core_verdict=a['core_original_observation_verdict'],
                       core_comment_zh=a['core_comment_zh'], resolution_note=a['resolution_note'])
            for f in BLIND_FIELDS:
                rec[f] = a[f'final_{f}']
        else:
            confidences = [rv[x]['sarcasm_confidence'] for x in rounds]
            rec.update(source='blind_agreement', final_sarcasm_3way=majority([rv[x]['sarcasm_3way'] for x in rounds]),
                       final_sarcasm=rv['A']['sarcasm_forced'],
                       label_assessment='consistent_clear' if min(confidences) >= 4 else 'consistent_boundary',
                       boundary_types='', comment_zh='', core_verdict='not_core', core_comment_zh='', resolution_note='')
            for f in BLIND_FIELDS:
                rec[f] = majority([rv[x][f] for x in rounds])
        for f in MAJORITY_FIELDS:
            rec[f] = majority([str(rv[x][f]) for x in rounds])
        rec['missing_visible_text'] = any(rv[x]['missing_visible_text'] for x in rounds)
        for f in ('extra_text_not_in_image', 'watermark_or_ui_text', 'occ25_covers'):
            rec[f] = ';'.join(sorted({s for x in rounds for s in rv[x][f]}))
        rec['boundary_notes_blind'] = ' | '.join(rv[x]['boundary_note'] for x in rounds if rv[x]['boundary_note'])
        rec['human_confirmation'] = 'pending'
        records.append(rec)
    records.sort(key=lambda d: d['sample_id'])

    def stratum_members(name):
        return [d for d in records if name in d['strata'].split(';')]

    strata_names = sorted({s for d in records for s in d['strata'].split(';')})
    summary = {}
    for name in strata_names:
        members = stratum_members(name)
        n = len(members)
        c = lambda pred: wilson(sum(1 for d in members if pred(d)), n)
        summary[name] = {
            'n': n, 'label1': sum(d['label_binary'] for d in members),
            'final_sarcasm_equals_label': c(lambda d: d['final_sarcasm'] == d['label_binary']),
            'blind_majority_equals_label': c(lambda d: Counter(d['blind_votes'].split('/')).most_common(1)[0][0] == str(d['label_binary'])
                                             and Counter(d['blind_votes'].split('/')).most_common(1)[0][1] > len(d['blind_votes'].split('/')) / 2),
            'blind_split': c(lambda d: len(set(d['blind_votes'].split('/'))) > 1),
            'label_assessment': dict(Counter(d['label_assessment'] for d in members)),
            'label_contestable_or_inconsistent': c(lambda d: d['label_assessment'] in ('contestable', 'inconsistent_with_definition')),
            'final_3way': dict(Counter(d['final_sarcasm_3way'] for d in members)),
            'ocr_major_or_empty': c(lambda d: d['ocr_fidelity'] in ('major_errors', 'text_input_empty')),
            'ocr_exact': c(lambda d: d['ocr_fidelity'] == 'exact'),
            'extra_text_not_in_image': c(lambda d: bool(d['extra_text_not_in_image'])),
            'watermark_or_ui_text': c(lambda d: bool(d['watermark_or_ui_text'])),
            'missing_visible_text': c(lambda d: d['missing_visible_text']),
            'key_text_all_in_crop': c(lambda d: d['key_text_in_crop'] == 'all'),
            'key_text_part_or_none_in_crop': c(lambda d: d['key_text_in_crop'] in ('part', 'none')),
            'no_text_in_image': c(lambda d: d['key_text_in_crop'] == 'no_text_in_image'),
            'text_alone_sufficient_yes': c(lambda d: d['text_alone_sufficient'] == 'yes'),
            'image_alone_sufficient_yes': c(lambda d: d['image_alone_sufficient'] == 'yes'),
            'picture_content_needed_yes': c(lambda d: d['picture_content_needed'] == 'yes'),
            'occ25_key_cue_removed_yes_or_partly': c(lambda d: d['occ25_key_cue_removed'] in ('yes', 'partly')),
            'occ25_covers_text': c(lambda d: any(x in d['occ25_covers'] for x in ('main_text', 'some_text'))),
            'occ25_covers_face_or_person': c(lambda d: 'face_or_person' in d['occ25_covers']),
            'cs20_readability_easy': c(lambda d: d['cs20_readability'] == 'easy'),
            'cs20_meaning_preserved_yes': c(lambda d: d['cs20_meaning_preserved'] == 'yes'),
            'cs20_meaning_preserved_no': c(lambda d: d['cs20_meaning_preserved'] == 'no'),
            'wd30_meaning_preserved_yes': c(lambda d: d['wd30_meaning_preserved'] == 'yes'),
            'wd30_meaning_preserved_no': c(lambda d: d['wd30_meaning_preserved'] == 'no'),
            'humor_present_yes': c(lambda d: d['humor_present'] == 'yes'),
            'mocking_or_ridicule_yes': c(lambda d: d['mocking_or_ridicule'] == 'yes'),
            'final_strict_sarcastic': c(lambda d: d['final_sarcasm'] == 1),
            'boundary_types': dict(Counter(t for d in members for t in d['boundary_types'].split(';') if t)),
            # existing predictions only (no new inference): majority of the three seeds equals the dataset label
            'text_mlp_clean_majority_correct': c(lambda d: (d['text_mlp_clean_pred'].split('/').count(str(d['label_binary'])) >= 2)),
            'image_mlp_clean_majority_correct': c(lambda d: (d['image_mlp_clean_pred'].split('/').count(str(d['label_binary'])) >= 2)),
        }
    base = [d for d in records if any(s.startswith('base_class') for s in d['strata'].split(';'))]
    summary['base_both_classes'] = {'n': len(base),
                                    'final_sarcasm_equals_label': wilson(sum(d['final_sarcasm'] == d['label_binary'] for d in base), len(base)),
                                    'label_contestable_or_inconsistent': wilson(sum(d['label_assessment'] in ('contestable', 'inconsistent_with_definition') for d in base), len(base)),
                                    'key_text_part_or_none_in_crop': wilson(sum(d['key_text_in_crop'] in ('part', 'none') for d in base), len(base)),
                                    'ocr_major_or_empty': wilson(sum(d['ocr_fidelity'] in ('major_errors', 'text_input_empty') for d in base), len(base)),
                                    'cs20_meaning_preserved_yes': wilson(sum(d['cs20_meaning_preserved'] == 'yes' for d in base), len(base)),
                                    'wd30_meaning_preserved_yes': wilson(sum(d['wd30_meaning_preserved'] == 'yes' for d in base), len(base))}
    # Q1: which reading tracks the dataset label? Rates conditional on the label do not depend on the 30/30 design.
    readings = {'strict_sarcasm_final': lambda d: d['final_sarcasm'] == 1,
                'strict_sarcasm_or_ambiguous_final': lambda d: d['final_sarcasm_3way'] in ('sarcastic', 'ambiguous'),
                'mocking_or_ridicule_yes': lambda d: d['mocking_or_ridicule'] == 'yes',
                'humor_present_yes': lambda d: d['humor_present'] == 'yes',
                # post hoc (added after 18 early v2 annotations were seen): the image group's manual-review notion of sarcasm,
                # "反义表达、嘲讽或挖苦" = irony OR mocking (Team_Review/image/manual_review/Manual_Review_Chinese.csv)
                'POSTHOC_broad_irony_or_mocking': lambda d: d['final_sarcasm'] == 1 or d['mocking_or_ridicule'] == 'yes'}
    pos = [d for d in base if d['label_binary'] == 1]
    neg = [d for d in base if d['label_binary'] == 0]
    reading_table = {}
    for name, fn in readings.items():
        tp, tn = sum(1 for d in pos if fn(d)), sum(1 for d in neg if not fn(d))
        reading_table[name] = {'class1_reading_yes': wilson(tp, len(pos)), 'class0_reading_no': wilson(tn, len(neg)),
                               'balanced_agreement': round((tp / len(pos) + tn / len(neg)) / 2, 4) if pos and neg else None,
                               'prevalence_weighted_agreement': round((538 * tp / len(pos) + 161 * tn / len(neg)) / 699, 4) if pos and neg else None}
    summary['Q1_reading_vs_label_base_sample'] = reading_table
    args.out.mkdir(parents=True)
    with (args.out / 'semantic_review_samples.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.out / 'stratum_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('n', 'final_sarcasm_equals_label', 'label_contestable_or_inconsistent',
                                                                  'cs20_meaning_preserved_yes', 'key_text_part_or_none_in_crop')}
                      for k, v in summary.items()}, indent=1))


if __name__ == '__main__':
    main()
