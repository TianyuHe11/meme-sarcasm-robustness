"""Print the exact counts and Wilson 95% intervals quoted in the semantic-review README (read-only).

Usage: python -I readme_numbers.py <semantic_review work dir>
"""
import csv
import math
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
recs = list(csv.DictReader(open(root / 'analysis/final/semantic_review_samples.csv', encoding='utf-8')))


def wil(k, n):
    z = 1.959964
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * max(0, c - h):.1f}, {100 * min(1, c + h):.1f}]"


def S(name):
    return [r for r in recs if name in r['strata'].split(';')]


def cnt(rows, f, vals):
    return sum(1 for r in rows if r[f] in vals)


def has_text(r):
    return 'main_text' in r['occ25_covers'] or 'some_text' in r['occ25_covers']


def maj(pred, value):
    return pred.split('/').count(value) >= 2


base = [r for r in recs if 'base_class0' in r['strata'] or 'base_class1' in r['strata']]
b0 = [r for r in base if r['label_binary'] == '0']
b1 = [r for r in base if r['label_binary'] == '1']
print('BASE60 cs20 yes', wil(cnt(base, 'cs20_meaning_preserved', {'yes'}), 60), '| partial', cnt(base, 'cs20_meaning_preserved', {'partial'}), '| no', cnt(base, 'cs20_meaning_preserved', {'no'}))
print('BASE60 cs20 readability', dict(Counter(r['cs20_readability'] for r in base)))
print('BASE60 wd30 yes', wil(cnt(base, 'wd30_meaning_preserved', {'yes'}), 60), '| partial', cnt(base, 'wd30_meaning_preserved', {'partial'}), '| no', wil(cnt(base, 'wd30_meaning_preserved', {'no'}), 60))
for nm in ('pop:T_cs20_breaks', 'pop:T_cs20_corrects'):
    rows = S(nm)
    print(nm, 'n', len(rows), 'label1', sum(r['label_binary'] == '1' for r in rows), '| cs20 yes', wil(cnt(rows, 'cs20_meaning_preserved', {'yes'}), len(rows)),
          '| partial', cnt(rows, 'cs20_meaning_preserved', {'partial'}), 'no', cnt(rows, 'cs20_meaning_preserved', {'no'}),
          '| readability', dict(Counter(r['cs20_readability'] for r in rows)), '| contest/incons', cnt(rows, 'label_assessment', {'contestable', 'inconsistent_with_definition'}))
for nm in ('pop:T_wd30_breaks', 'pop:T_wd30_corrects'):
    for r in S(nm):
        print(nm, r['sample_id'], r['label_binary'], 'wd30', r['wd30_meaning_preserved'], 'assess', r['label_assessment'], '| fusion wd30', r['fusion_textrun_word_delete_30_pred'])
for nm in ('pop:T_notext_breaks', 'pop:T_notext_corrects'):
    rows = S(nm)
    print(nm, 'n', len(rows), 'label1', sum(r['label_binary'] == '1' for r in rows), '| img alone yes', wil(cnt(rows, 'image_alone_sufficient', {'yes'}), len(rows)),
          '| key text all in crop', wil(cnt(rows, 'key_text_in_crop', {'all'}), len(rows)), '| legible', dict(Counter(r['crop_text_legible'] for r in rows)),
          '| text alone yes', cnt(rows, 'text_alone_sufficient', {'yes'}), '| textMLP ok', sum(maj(r['text_mlp_clean_pred'], r['label_binary']) for r in rows),
          '| contest/incons', cnt(rows, 'label_assessment', {'contestable', 'inconsistent_with_definition'}))
rows = S('pop:V_gray_class0_loss')
print('GRAY40 final=0', wil(sum(r['final_sarcasm'] == '0' for r in rows), 40), '| consistent', cnt(rows, 'label_assessment', {'consistent_clear', 'consistent_boundary'}),
      '| text alone yes', wil(cnt(rows, 'text_alone_sufficient', {'yes'}), 40), 'partial', cnt(rows, 'text_alone_sufficient', {'partial'}), 'no', cnt(rows, 'text_alone_sufficient', {'no'}),
      '| textMLP clean maj 0', wil(sum(maj(r['text_mlp_clean_pred'], '0') for r in rows), 40), '| imgMLP clean maj 0', sum(maj(r['image_mlp_clean_pred'], '0') for r in rows),
      '| fusion gray', dict(Counter(r['fusion_visualrun_gray_pred'] for r in rows)))
print('GRAY40 text alone yes AND textMLP maj 0:', sum(r['text_alone_sufficient'] == 'yes' and maj(r['text_mlp_clean_pred'], '0') for r in rows))
print('BASE60 occ covers text', wil(sum(has_text(r) for r in base), 60), '| face', wil(sum('face_or_person' in r['occ25_covers'] for r in base), 60),
      '| key cue yes/partly', wil(cnt(base, 'occ25_key_cue_removed', {'yes', 'partly'}), 60), '| yes', cnt(base, 'occ25_key_cue_removed', {'yes'}),
      '| background only', sum(r['occ25_covers'] == 'background_only' for r in base))
rows = S('pop:V_occ25_rescue')
print('OCC RESCUE8 key cue yes/partly', cnt(rows, 'occ25_key_cue_removed', {'yes', 'partly'}), 'yes', cnt(rows, 'occ25_key_cue_removed', {'yes'}),
      '| covers text', sum(has_text(r) for r in rows), '| label1', sum(r['label_binary'] == '1' for r in rows),
      '| contest/incons', cnt(rows, 'label_assessment', {'contestable', 'inconsistent_with_definition'}), [r['sample_id'] + ':' + r['label_binary'] for r in rows])
print('BASE60 OCR exact', wil(cnt(base, 'ocr_fidelity', {'exact'}), 60), 'minor', cnt(base, 'ocr_fidelity', {'minor_errors'}),
      'major', wil(cnt(base, 'ocr_fidelity', {'major_errors', 'text_input_empty'}), 60), '| watermark/ui', wil(sum(bool(r['watermark_or_ui_text']) for r in base), 60),
      '| extra not in image', sum(bool(r['extra_text_not_in_image']) for r in base), '| missing visible', sum(r['missing_visible_text'] == 'True' for r in base))
print('ALL181 OCR major', [(r['sample_id'], r['ocr_fidelity']) for r in recs if r['ocr_fidelity'] in ('major_errors', 'text_input_empty')],
      '| extra not in image', [(r['sample_id'], r['extra_text_not_in_image'][:60]) for r in recs if r['extra_text_not_in_image']])
print('BASE60 key text all in crop', wil(cnt(base, 'key_text_in_crop', {'all'}), 60), 'part', cnt(base, 'key_text_in_crop', {'part'}), 'none', cnt(base, 'key_text_in_crop', {'none'}),
      '| part/none', wil(cnt(base, 'key_text_in_crop', {'part', 'none'}), 60), '| legible', dict(Counter(r['crop_text_legible'] for r in base)))
for nm in ('pop:V_clean_fusion_helps', 'pop:V_clean_fusion_hurts'):
    rows = S(nm)
    print(nm, len(rows), 'label1', sum(r['label_binary'] == '1' for r in rows), '| final=label', sum(r['final_sarcasm'] == r['label_binary'] for r in rows),
          '| contest/incons', cnt(rows, 'label_assessment', {'contestable', 'inconsistent_with_definition'}), '| final strict 1', sum(r['final_sarcasm'] == '1' for r in rows))
print('ALL181 assessment', dict(Counter(r['label_assessment'] for r in recs)), '| by label:', {l: dict(Counter(r['label_assessment'] for r in recs if r['label_binary'] == l)) for l in '01'})
print('ALL181 label x final strict', dict(Counter((r['label_binary'], r['final_sarcasm']) for r in recs)))
print('BASE class1 boundary', dict(Counter(t for r in b1 for t in r['boundary_types'].split(';') if t).most_common()))
print('BASE class0 boundary', dict(Counter(t for r in b0 for t in r['boundary_types'].split(';') if t).most_common()))
print('BASE humor yes: class1', cnt(b1, 'humor_present', {'yes'}), 'class0', cnt(b0, 'humor_present', {'yes'}))
print('BASE mocking yes: class1', cnt(b1, 'mocking_or_ridicule', {'yes'}), 'class0', cnt(b0, 'mocking_or_ridicule', {'yes'}))
print('BASE strict 1: class1', cnt(b1, 'final_sarcasm', {'1'}), 'class0', cnt(b0, 'final_sarcasm', {'1'}))
print('BASE strict-or-ambiguous: class1', cnt(b1, 'final_sarcasm_3way', {'sarcastic', 'ambiguous'}), 'class0', cnt(b0, 'final_sarcasm_3way', {'sarcastic', 'ambiguous'}))
print('BASE source', dict(Counter((r['label_binary'], r['source']) for r in base)))
