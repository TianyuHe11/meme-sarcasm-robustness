"""Supplementary read-only checks cited in the reproduction record (README §1, §4, §8).

a) random image-replacement diagnostic (fusion), new vs reference
b) handoff doc numbers: visual_mlp_control.md:55 (0.2215) and text_robustness.md:80 (-0.0097) vs the data
c) validation/train content duplicates (image SHA256 + exact text_input); Test is NOT read
d) bootstrap seed sensitivity of the occlusion drop-advantage CI (seed 20261104 and seeds 0-19, 4000 reps)
e) effect of flipping one near-threshold prediction on its group's F1_0 / Macro-F1
f) 699 validation image files vs the image group's sample_manifest image_sha256 pins

Usage: python -I -X utf8 supplementary_checks.py --handoff <H> --new <full out> --data <dataset root> --checks <checks dir> --out <json>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('handoff', 'new', 'data', 'checks', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    h, n, d, checks = (p.resolve() for p in (args.handoff, args.new, args.data, args.checks))
    ref_visual = h / 'repo/outputs/multimodal_visual/visual_v1_20261104/validation'
    report = {}

    # a) random image-replacement diagnostic
    new_sum = json.loads((n / 'visual/validation/replacement_summary.json').read_text(encoding='utf-8'))
    ref_sum = json.loads((ref_visual / 'replacement_summary.json').read_text(encoding='utf-8'))
    per_seed = {r['seed']: r for r in read_csv(n / 'visual/validation/replacement_diagnostics.csv')}
    report['a_replacement_diagnostic'] = {
        'new_summary': new_sum, 'reference_summary': ref_sum,
        'max_abs_summary_diff': max(abs(new_sum[k] - ref_sum[k]) for k in new_sum),
        'per_seed_flip_rate': {s: float(r['flip_rate']) for s, r in per_seed.items()},
        'per_seed_mean_abs_change': {s: float(r['mean_absolute_probability_change']) for s, r in per_seed.items()}}

    # b) handoff doc numbers
    agg = {r['condition']: r for r in read_csv(h / 'assets/image_visual_handoff/image_reference/aggregate.csv')}
    doc_visual = (h / 'repo/docs/multimodal_visual_mlp_control.md').read_text(encoding='utf-8').splitlines()
    doc_text = (h / 'repo/docs/multimodal_text_robustness.md').read_text(encoding='utf-8').splitlines()
    wd30 = next(r for r in read_csv(n / 'text/analysis/verified_comparison.csv')
                if r['model'] == 'fusion' and r['condition'] == 'word_delete_30')
    report['b_doc_numbers'] = {
        'visual_mlp_control_md_line55': doc_visual[54],
        'image_linear_blur_sigma4_f1_0_mean_data': float(agg['blur_sigma4']['f1_0_mean']),
        'text_robustness_md_line80': doc_text[79],
        'fusion_word_delete_30_drop_ci_low_data': float(wd30['drop_macro_f1_paired_95ci_low']),
        'fusion_word_delete_30_drop_ci_low_4dp': round(float(wd30['drop_macro_f1_paired_95ci_low']), 4)}

    # c) validation/train duplicates (Test is never opened)
    def rows(split):
        return read_csv(d / split / 'metadata.csv')
    val, train = rows('validation'), rows('train')
    digest = lambda split, r: hashlib.sha256((d / split / r['image_path']).read_bytes()).hexdigest()
    train_by_image = {}
    for r in train:
        train_by_image.setdefault(digest('train', r), []).append(r)
    image_dups = [{'validation_id': r['sample_id'], 'validation_label': int(r['sarcasm_binary']), 'train_id': t['sample_id'],
                   'train_label': int(t['sarcasm_binary']), 'same_text_input': r['text_input'] == t['text_input']}
                  for r in val for t in train_by_image.get(digest('validation', r), [])]
    train_text = {}
    for t in train:
        if t['text_input'].strip():
            train_text.setdefault(t['text_input'], []).append(t['sample_id'])
    text_dups = {r['sample_id']: train_text[r['text_input']] for r in val if r['text_input'].strip() and r['text_input'] in train_text}
    report['c_validation_train_duplicates'] = {'identical_image_pairs': image_dups, 'exact_text_matches': text_dups,
                                               'n_exact_text_matches': len(text_dups)}

    # d) bootstrap seed sensitivity (same estimator as analyze_image_mlp_control.bootstrap_f1)
    y = np.array([int(r['sarcasm_binary']) for r in val])
    def preds(run, cond):
        folder = 'predictions_shared' if run == 'visual/validation' else 'predictions'
        return np.array([[int(r['predicted_label']) for r in read_csv(n / run / folder / cond / f'seed{s}.csv')] for s in (42, 43, 44)])
    def boot(pred, idx):
        yy, pp = y[idx][None], pred[:, idx]
        tn = ((yy == 0) & (pp == 0)).sum(-1)
        tp = ((yy == 1) & (pp == 1)).sum(-1)
        err = (yy != pp).sum(-1)
        f0 = np.where(2 * tn + err > 0, 2 * tn / np.maximum(2 * tn + err, 1), 0.0)
        f1 = np.where(2 * tp + err > 0, 2 * tp / np.maximum(2 * tp + err, 1), 0.0)
        return ((f0 + f1) / 2).mean(0)
    fusion = {c: preds('visual/validation', c) for c in ('clean', 'occlusion_10', 'occlusion_25')}
    image = {c: preds('image_mlp/validation', c) for c in ('clean', 'occlusion_10', 'occlusion_25')}
    sensitivity = []
    for seed in [20261104] + list(range(20)):
        idx = np.random.default_rng(seed).integers(0, len(y), size=(4000, len(y)))
        clean_delta = boot(fusion['clean'], idx) - boot(image['clean'], idx)
        row = {'seed': seed}
        for c in ('occlusion_10', 'occlusion_25'):
            lo, hi = np.quantile((boot(fusion[c], idx) - boot(image[c], idx)) - clean_delta, [.025, .975])
            row[c] = [round(float(lo), 6), round(float(hi), 6)]
        sensitivity.append(row)
    alt = sensitivity[1:]
    report['d_bootstrap_seed_sensitivity'] = {
        'replicates': 4000, 'seeds_alternative': '0-19', 'rows': sensitivity,
        'occlusion_10_low_range_alt': [min(r['occlusion_10'][0] for r in alt), max(r['occlusion_10'][0] for r in alt)],
        'occlusion_10_excludes_0_alt': sum(r['occlusion_10'][0] > 0 for r in alt),
        'occlusion_25_excludes_0_alt': sum(r['occlusion_25'][0] > 0 for r in alt)}

    # e) single-flip impact for the near-threshold predictions
    metrics = {(r['experiment'], r['model'], r['condition'], r['seed']): r
               for r in read_csv(checks / 'full_vs_reference/05_metrics_by_model_condition_seed.csv')}
    exp_of = {'visual_fusion': 'visual_fusion', 'image_mlp_control': 'image_mlp_control', 'text_noise': 'text_noise'}
    def f1s(tn, fp, fn, tp):
        f0 = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        return f0, (f0 + f1) / 2
    impacts = []
    for r in read_csv(checks / 'full_vs_reference/13_near_threshold_predictions.csv'):
        m = metrics[(exp_of[r['experiment']], r['model'], r['condition'], r['seed'])]
        tn, fp, fn, tp = (int(float(m[f'{k}_new'])) for k in ('tn', 'fp', 'fn', 'tp'))
        f0, mac = f1s(tn, fp, fn, tp)
        y_true, pred = int(r['true_label']), int(r['new_pred'])
        if y_true == 0:
            tn2, fp2, fn2, tp2 = (tn - 1, fp + 1, fn, tp) if pred == 0 else (tn + 1, fp - 1, fn, tp)
        else:
            tn2, fp2, fn2, tp2 = (tn, fp, fn - 1, tp + 1) if pred == 0 else (tn, fp, fn + 1, tp - 1)
        g0, mac2 = f1s(tn2, fp2, fn2, tp2)
        impacts.append({'sample_id': r['sample_id'], 'group': f"{r['model']}/{r['condition']}/seed{r['seed']}",
                        'abs_delta_f1_0': abs(g0 - f0), 'abs_delta_macro_f1': abs(mac2 - mac)})
    report['e_single_flip_impact'] = {
        'n_near_threshold_predictions': len(impacts),
        'abs_delta_f1_0_range': [min(i['abs_delta_f1_0'] for i in impacts), max(i['abs_delta_f1_0'] for i in impacts)],
        'abs_delta_macro_f1_range': [min(i['abs_delta_macro_f1'] for i in impacts), max(i['abs_delta_macro_f1'] for i in impacts)]}

    # f) validation image pins
    pins = read_csv(h / 'assets/image_visual_handoff/sample_manifest.csv')
    by_id = {r['sample_id']: r for r in val}
    mismatched = [p['sample_id'] for p in pins if digest('validation', by_id[p['sample_id']]) != p['image_sha256']]
    report['f_validation_image_pins'] = {'checked': len(pins), 'mismatched': mismatched}

    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    summary = {k: v for k, v in report.items() if k != 'd_bootstrap_seed_sensitivity'}
    summary['d_bootstrap_seed_sensitivity'] = {k: v for k, v in report['d_bootstrap_seed_sensitivity'].items() if k != 'rows'}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for row in sensitivity:
        print('bootstrap seed', row['seed'], 'occlusion_10', row['occlusion_10'], 'occlusion_25', row['occlusion_25'])


if __name__ == '__main__':
    main()
