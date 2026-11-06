"""Compare an independent `full` reproduction with the reference outputs shipped in the handoff ZIP.

Read-only with respect to the handoff, the dataset and the new run; writes only into --out (must be new).
Written independently of the handoff's own audit code: metrics are recounted here from raw
prediction rows with plain confusion-count formulas, and every comparison is reported, not hidden.

Usage (from anywhere; run with the reproduction venv because torch is needed for the .pt features):
  python -I -X utf8 compare_with_reference.py --handoff <handoff top-level> --new <full out dir>
         --data <dataset root> --out <new checks dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

SEEDS = (42, 43, 44)
VISUAL_CONDITIONS = ('clean', 'blur_sigma1', 'blur_sigma2', 'blur_sigma4',
                     'occlusion_10', 'occlusion_25', 'occlusion_40', 'gray')
TEXT_CONDITIONS = ('clean', 'char_delete_05', 'char_delete_10', 'char_delete_20',
                   'char_substitute_05', 'char_substitute_10', 'char_substitute_20',
                   'word_delete_10', 'word_delete_20', 'word_delete_30', 'no_text')
METRICS = ('macro_f1', 'accuracy', 'precision_0', 'recall_0', 'f1_0',
           'precision_1', 'recall_1', 'f1_1')
COUNTS = ('tn', 'fp', 'fn', 'tp')
SHARED_COLUMNS = ['sample_id', 'true_label', 'predicted_label', 'probability_1', 'model_name', 'split', 'seed']


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        rows = [{'note': 'no rows'}]
    fields = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def recount(y, pred) -> dict:
    tn = sum(1 for a, b in zip(y, pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y, pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, pred) if a == 1 and b == 0)
    tp = sum(1 for a, b in zip(y, pred) if a == 1 and b == 1)
    div = lambda a, b: a / b if b else 0.0
    out = {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'accuracy': (tn + tp) / len(y)}
    out['precision_0'], out['recall_0'] = div(tn, tn + fn), div(tn, tn + fp)
    out['precision_1'], out['recall_1'] = div(tp, tp + fp), div(tp, tp + fn)
    out['f1_0'] = div(2 * tn, 2 * tn + fn + fp)
    out['f1_1'] = div(2 * tp, 2 * tp + fp + fn)
    out['macro_f1'] = (out['f1_0'] + out['f1_1']) / 2
    return out


def load_predictions(path: Path) -> dict:
    rows = read_csv(path)
    return {
        'columns': list(rows[0]) if rows else [],
        'ids': [r['sample_id'] for r in rows],
        'y': [int(r['true_label']) for r in rows],
        'pred': [int(r['predicted_label']) for r in rows],
        'prob': [float(r['probability_1']) for r in rows],
        'model_name': sorted({r['model_name'] for r in rows}),
        'split': sorted({r['split'] for r in rows}),
        'seed': sorted({int(r['seed']) for r in rows}),
        'rows': rows,
    }


def compare_prediction_file(group: dict, ref_path: Path, new_path: Path, truth_ids, truth_y,
                            disagreements: list) -> dict:
    ref, new = load_predictions(ref_path), load_predictions(new_path)
    record = dict(group)
    record['ref_file'] = ref_path.as_posix()
    record['new_file'] = new_path.as_posix()
    record['bytes_identical'] = sha256(ref_path) == sha256(new_path)
    record['n_ref'], record['n_new'] = len(ref['ids']), len(new['ids'])
    record['schema_ok_ref'] = ref['columns'][:len(SHARED_COLUMNS)] == SHARED_COLUMNS
    record['schema_ok_new'] = new['columns'][:len(SHARED_COLUMNS)] == SHARED_COLUMNS
    record['ids_order_match_dataset_ref'] = ref['ids'] == truth_ids
    record['ids_order_match_dataset_new'] = new['ids'] == truth_ids
    record['labels_match_dataset_ref'] = ref['y'] == truth_y
    record['labels_match_dataset_new'] = new['y'] == truth_y
    record['threshold_0p5_rule_ref'] = ref['pred'] == [int(p >= 0.5) for p in ref['prob']]
    record['threshold_0p5_rule_new'] = new['pred'] == [int(p >= 0.5) for p in new['prob']]
    record['prob_in_0_1_new'] = all(0.0 <= p <= 1.0 and math.isfinite(p) for p in new['prob'])
    record['meta_columns_match'] = (ref['model_name'], ref['split'], ref['seed']) == (new['model_name'], new['split'], new['seed'])
    record['model_name'], record['seed_column'] = '|'.join(new['model_name']), '|'.join(map(str, new['seed']))
    n = min(len(ref['ids']), len(new['ids']))
    diffs = [abs(a - b) for a, b in zip(ref['prob'][:n], new['prob'][:n])]
    record['label_disagreements'] = sum(1 for a, b in zip(ref['pred'][:n], new['pred'][:n]) if a != b)
    record['prob_exact_equal_rows'] = sum(1 for d in diffs if d == 0.0)
    record['prob_max_abs_diff'] = max(diffs) if diffs else float('nan')
    record['prob_mean_abs_diff'] = statistics.mean(diffs) if diffs else float('nan')
    record['min_abs_margin_to_0p5_ref'] = min(abs(p - 0.5) for p in ref['prob'])
    record['min_abs_margin_to_0p5_new'] = min(abs(p - 0.5) for p in new['prob'])
    # Any remaining columns of extended files (condition/perturbation/...) must match too.
    extra = [c for c in new['columns'] if c not in SHARED_COLUMNS]
    record['extra_columns_match'] = all(
        [r.get(c) for r in ref['rows']] == [r.get(c) for r in new['rows']] for c in extra) if extra else ''
    for i in range(n):
        if ref['pred'][i] != new['pred'][i] or ref['ids'][i] != new['ids'][i]:
            disagreements.append({**group, 'row': i, 'sample_id_ref': ref['ids'][i], 'sample_id_new': new['ids'][i],
                                  'true_label': new['y'][i], 'ref_pred': ref['pred'][i], 'new_pred': new['pred'][i],
                                  'ref_p1': ref['prob'][i], 'new_p1': new['prob'][i]})
    record['_new_pred'], record['_ref_pred'] = new['pred'], ref['pred']
    record['_new_prob'], record['_ref_prob'] = new['prob'], ref['prob']
    return record


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compare_tables(name: str, ref_path: Path, new_path: Path, key_fields: list[str], out_rows: list,
                   tolerance: float = 0.0) -> dict:
    """Field-by-field comparison of two CSV tables keyed by key_fields."""
    ref_rows, new_rows = read_csv(ref_path), read_csv(new_path)
    summary = {'table': name, 'ref_file': ref_path.as_posix(), 'new_file': new_path.as_posix(),
               'bytes_identical': sha256(ref_path) == sha256(new_path),
               'rows_ref': len(ref_rows), 'rows_new': len(new_rows),
               'columns_identical': (list(ref_rows[0]) if ref_rows else []) == (list(new_rows[0]) if new_rows else [])}
    key = lambda r: tuple(r.get(k, '') for k in key_fields)
    ref_map, new_map = {key(r): r for r in ref_rows}, {key(r): r for r in new_rows}
    summary['keys_identical'] = list(ref_map) == list(new_map)
    max_diff, n_cells, n_diff, text_mismatch = 0.0, 0, 0, 0
    for k, ref in ref_map.items():
        new = new_map.get(k)
        if new is None:
            text_mismatch += 1
            continue
        for field, ref_value in ref.items():
            if field in key_fields:
                continue
            new_value = new.get(field)
            a, b = numeric(ref_value), numeric(new_value)
            n_cells += 1
            if a is not None and b is not None:
                d = abs(a - b) if not (math.isnan(a) and math.isnan(b)) else 0.0
                max_diff = max(max_diff, d)
                if d > tolerance:
                    n_diff += 1
                    out_rows.append({'table': name, 'key': '|'.join(k), 'field': field,
                                     'reference': ref_value, 'new': new_value, 'abs_diff': d})
            elif ref_value != new_value:
                text_mismatch += 1
                n_diff += 1
                out_rows.append({'table': name, 'key': '|'.join(k), 'field': field,
                                 'reference': ref_value, 'new': new_value, 'abs_diff': ''})
    summary.update(cells_compared=n_cells, cells_different=n_diff, max_abs_numeric_diff=max_diff,
                   text_mismatches=text_mismatch)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    handoff, new_root, data, out = (p.resolve() for p in (args.handoff, args.new, args.data, args.out))
    out.mkdir(parents=True, exist_ok=False)
    repo = handoff / 'repo'
    ref_visual = repo / 'outputs/multimodal_visual/visual_v1_20261104/validation'
    ref_image = repo / 'outputs/multimodal_visual/image_mlp_control_20261104/validation'
    ref_image_analysis = repo / 'outputs/multimodal_visual/image_mlp_control_20261104/analysis'
    ref_text = repo / 'outputs/multimodal_text/text_v1_20261104/validation'
    ref_text_analysis = repo / 'outputs/multimodal_text/text_v1_20261104/analysis'
    new_visual, new_image, new_text = new_root / 'visual/validation', new_root / 'image_mlp/validation', new_root / 'text/validation'
    new_image_analysis, new_text_analysis = new_root / 'image_mlp/analysis', new_root / 'text/analysis'

    truth = read_csv(data / 'validation/metadata.csv')
    truth_ids = [r['sample_id'] for r in truth]
    truth_y = [int(r['sarcasm_binary']) for r in truth]
    bundle = handoff / 'assets/image_visual_handoff'
    sample_manifest = read_csv(bundle / 'sample_manifest.csv')
    report = {'dataset_validation_metadata_sha256': sha256(data / 'validation/metadata.csv'),
              'n_validation_rows': len(truth_ids), 'unique_ids': len(set(truth_ids)),
              'class_counts': {'0': truth_y.count(0), '1': truth_y.count(1)},
              'sample_manifest_ids_order_match_dataset': [r['sample_id'] for r in sample_manifest] == truth_ids,
              'sample_manifest_labels_match_dataset': [int(r['true_label']) for r in sample_manifest] == truth_y}

    # ---------- 1. byte-level comparison of every reference file that has a counterpart ----------
    byte_rows = []
    for label, ref_dir, new_dir in [('visual', ref_visual, new_visual), ('image_mlp', ref_image, new_image),
                                    ('image_mlp_analysis', ref_image_analysis, new_image_analysis),
                                    ('text', ref_text, new_text), ('text_analysis', ref_text_analysis, new_text_analysis)]:
        ref_files = sorted(p.relative_to(ref_dir).as_posix() for p in ref_dir.rglob('*') if p.is_file())
        new_files = sorted(p.relative_to(new_dir).as_posix() for p in new_dir.rglob('*') if p.is_file())
        for rel in sorted(set(ref_files) | set(new_files)):
            ref_path, new_path = ref_dir / rel, new_dir / rel
            row = {'run': label, 'relative_path': rel, 'in_reference': ref_path.is_file(), 'in_new': new_path.is_file()}
            if ref_path.is_file() and new_path.is_file():
                row['ref_sha256'], row['new_sha256'] = sha256(ref_path), sha256(new_path)
                row['bytes_identical'] = row['ref_sha256'] == row['new_sha256']
            byte_rows.append(row)
    write_csv(out / '01_file_level_sha256_comparison.csv', byte_rows)
    report['file_level'] = {
        'files_compared': sum(1 for r in byte_rows if r.get('bytes_identical') is not None),
        'bytes_identical': sum(1 for r in byte_rows if r.get('bytes_identical') is True),
        'bytes_different': sorted(f"{r['run']}/{r['relative_path']}" for r in byte_rows if r.get('bytes_identical') is False),
        'only_in_reference': sorted(f"{r['run']}/{r['relative_path']}" for r in byte_rows if r['in_reference'] and not r['in_new']),
        'only_in_new': sorted(f"{r['run']}/{r['relative_path']}" for r in byte_rows if r['in_new'] and not r['in_reference'])}

    # ---------- 2. the 114 prediction groups (+3 replacement files) ----------
    groups = []
    for condition in VISUAL_CONDITIONS:
        for seed in SEEDS:
            groups.append(({'experiment': 'visual_fusion', 'model': 'fusion', 'condition': condition, 'seed': seed},
                           f'predictions_shared/{condition}/seed{seed}.csv', ref_visual, new_visual))
    for condition in VISUAL_CONDITIONS:
        for seed in SEEDS:
            groups.append(({'experiment': 'image_mlp_control', 'model': 'image_mlp', 'condition': condition, 'seed': seed},
                           f'predictions/{condition}/seed{seed}.csv', ref_image, new_image))
    for model in ('text_mlp', 'fusion'):
        for condition in TEXT_CONDITIONS:
            for seed in SEEDS:
                groups.append(({'experiment': 'text_noise', 'model': model, 'condition': condition, 'seed': seed},
                               f'predictions/{model}/{condition}/seed{seed}.csv', ref_text, new_text))
    disagreements, group_rows, recounted = [], [], {}
    for group, rel, ref_dir, new_dir in groups:
        record = compare_prediction_file(group, ref_dir / rel, new_dir / rel, truth_ids, truth_y, disagreements)
        key = (group['experiment'], group['model'], group['condition'], group['seed'])
        recounted[key] = {'new': recount(truth_y, record['_new_pred']), 'ref': recount(truth_y, record['_ref_pred'])}
        group_rows.append({k: v for k, v in record.items() if not k.startswith('_')})
    # extended visual prediction files must equal their shared counterparts and the reference
    for condition in VISUAL_CONDITIONS:
        for seed in SEEDS:
            group = {'experiment': 'visual_fusion_extended', 'model': 'fusion', 'condition': condition, 'seed': seed}
            record = compare_prediction_file(group, ref_visual / f'predictions/{condition}/seed{seed}.csv',
                                             new_visual / f'predictions/{condition}/seed{seed}.csv', truth_ids, truth_y, disagreements)
            group_rows.append({k: v for k, v in record.items() if not k.startswith('_')})
    replacement_rows = []
    for seed in SEEDS:
        ref_rows = read_csv(ref_visual / f'replacement/seed{seed}.csv')
        new_rows = read_csv(new_visual / f'replacement/seed{seed}.csv')
        diffs = [abs(float(a['replacement_probability_1']) - float(b['replacement_probability_1'])) for a, b in zip(ref_rows, new_rows)]
        replacement_rows.append({'seed': seed, 'bytes_identical': sha256(ref_visual / f'replacement/seed{seed}.csv') == sha256(new_visual / f'replacement/seed{seed}.csv'),
            'n_ref': len(ref_rows), 'n_new': len(new_rows),
            'ids_order_match': [r['sample_id'] for r in ref_rows] == [r['sample_id'] for r in new_rows] == truth_ids,
            'donors_match': [r['donor_sample_id'] for r in ref_rows] == [r['donor_sample_id'] for r in new_rows],
            'replacement_label_disagreements': sum(a['replacement_predicted_label'] != b['replacement_predicted_label'] for a, b in zip(ref_rows, new_rows)),
            'flip_flag_disagreements': sum(a['prediction_flipped'] != b['prediction_flipped'] for a, b in zip(ref_rows, new_rows)),
            'replacement_prob_max_abs_diff': max(diffs)})
    write_csv(out / '02_prediction_groups_comparison.csv', group_rows)
    write_csv(out / '03_per_sample_label_disagreements.csv', disagreements)
    write_csv(out / '04_replacement_diagnostic_comparison.csv', replacement_rows)
    main_groups = [r for r in group_rows if r['experiment'] != 'visual_fusion_extended']
    report['prediction_groups'] = {
        'groups': len(main_groups), 'rows': sum(r['n_new'] for r in main_groups),
        'all_ids_order_match_dataset_new': all(r['ids_order_match_dataset_new'] for r in group_rows),
        'all_ids_order_match_dataset_ref': all(r['ids_order_match_dataset_ref'] for r in group_rows),
        'all_labels_match_dataset_new': all(r['labels_match_dataset_new'] for r in group_rows),
        'all_threshold_0p5_rule_new': all(r['threshold_0p5_rule_new'] for r in group_rows),
        'all_threshold_0p5_rule_ref': all(r['threshold_0p5_rule_ref'] for r in group_rows),
        'all_meta_columns_match': all(r['meta_columns_match'] for r in group_rows),
        'groups_bytes_identical': sum(1 for r in main_groups if r['bytes_identical']),
        'total_label_disagreements': sum(r['label_disagreements'] for r in main_groups),
        'groups_with_label_disagreements': sum(1 for r in main_groups if r['label_disagreements']),
        'max_prob_abs_diff_overall': max(r['prob_max_abs_diff'] for r in main_groups),
        'rows_with_exact_equal_probability': sum(r['prob_exact_equal_rows'] for r in main_groups),
        'min_abs_margin_to_0p5_new_overall': min(r['min_abs_margin_to_0p5_new'] for r in main_groups),
        'replacement_files_bytes_identical': sum(1 for r in replacement_rows if r['bytes_identical'])}
    for experiment in ('visual_fusion', 'image_mlp_control', 'text_noise'):
        subset = [r for r in main_groups if r['experiment'] == experiment]
        report['prediction_groups'][experiment] = {
            'groups': len(subset), 'bytes_identical': sum(1 for r in subset if r['bytes_identical']),
            'label_disagreements': sum(r['label_disagreements'] for r in subset),
            'max_prob_abs_diff': max(r['prob_max_abs_diff'] for r in subset)}

    # ---------- 3. metrics: published new vs published reference vs independent recount ----------
    metric_rows, metric_issue_rows = [], []
    sources = [('visual_fusion', 'fusion', ref_visual / 'metrics.csv', new_visual / 'metrics.csv', None),
               ('image_mlp_control', 'image_mlp', ref_image / 'metrics.csv', new_image / 'metrics.csv', None),
               ('text_noise', None, ref_text / 'metrics.csv', new_text / 'metrics.csv', 'model')]
    for experiment, fixed_model, ref_path, new_path, model_field in sources:
        ref_map = {(r[model_field] if model_field else fixed_model, r['condition'], int(r['seed'])): r for r in read_csv(ref_path)}
        new_map = {(r[model_field] if model_field else fixed_model, r['condition'], int(r['seed'])): r for r in read_csv(new_path)}
        if list(ref_map) != list(new_map):
            metric_issue_rows.append({'experiment': experiment, 'issue': 'metric row keys/order differ'})
        for key, new in new_map.items():
            ref = ref_map[key]
            model, condition, seed = key
            rc = recounted[(experiment, model, condition, seed)]
            row = {'experiment': experiment, 'model': model, 'condition': condition, 'seed': seed}
            for metric in METRICS + COUNTS:
                n_value, r_value = float(new[metric]), float(ref[metric])
                row[f'{metric}_new'] = n_value
                row[f'{metric}_ref'] = r_value
                row[f'{metric}_diff'] = n_value - r_value
                if abs(n_value - rc['new'][metric]) > 1e-12:
                    metric_issue_rows.append({'experiment': experiment, 'model': model, 'condition': condition, 'seed': seed,
                                              'issue': f'new published {metric} != independent recount', 'published': n_value,
                                              'recount': rc['new'][metric]})
                if abs(r_value - rc['ref'][metric]) > 1e-12:
                    metric_issue_rows.append({'experiment': experiment, 'model': model, 'condition': condition, 'seed': seed,
                                              'issue': f'reference published {metric} != independent recount', 'published': r_value,
                                              'recount': rc['ref'][metric]})
            for metric in METRICS:
                d_new, d_ref = float(new['drop_' + metric]), float(ref['drop_' + metric])
                clean_rc = recounted[(experiment, model, 'clean', seed)]['new'][metric]
                if abs(d_new - (clean_rc - rc['new'][metric])) > 1e-12:
                    metric_issue_rows.append({'experiment': experiment, 'model': model, 'condition': condition, 'seed': seed,
                                              'issue': f'new drop_{metric} != recount', 'published': d_new,
                                              'recount': clean_rc - rc['new'][metric]})
                row[f'drop_{metric}_diff'] = d_new - d_ref
            for extra in ('flip_rate', 'mean_abs_probability_change', 'mean_signed_probability_change'):
                if extra in new:
                    row[f'{extra}_new'], row[f'{extra}_ref'] = float(new[extra]), float(ref[extra])
                    row[f'{extra}_diff'] = float(new[extra]) - float(ref[extra])
            metric_rows.append(row)
    write_csv(out / '05_metrics_by_model_condition_seed.csv', metric_rows)
    write_csv(out / '06_metric_integrity_issues.csv', metric_issue_rows)
    max_metric_diff = max(abs(r[f'{m}_diff']) for r in metric_rows for m in METRICS)
    report['metrics'] = {'records': len(metric_rows), 'max_abs_metric_diff_vs_reference': max_metric_diff,
                         'records_with_any_metric_diff': sum(1 for r in metric_rows if any(r[f'{m}_diff'] != 0 for m in METRICS + COUNTS)),
                         'integrity_issues': len(metric_issue_rows),
                         'max_abs_class0_diff': max(abs(r[f'{m}_diff']) for r in metric_rows for m in ('precision_0', 'recall_0', 'f1_0', 'tn', 'fp'))}

    # ---------- 4. aggregates (three-seed mean / sample SD) ----------
    agg_rows, table_summaries, table_diff_rows = [], [], []
    for experiment, model_field, ref_path, new_path in [
            ('visual_fusion', None, ref_visual / 'aggregate.csv', new_visual / 'aggregate.csv'),
            ('image_mlp_control', None, ref_image / 'aggregate.csv', new_image / 'aggregate.csv'),
            ('text_noise', 'model', ref_text / 'aggregate.csv', new_text / 'aggregate.csv')]:
        ref_map = {((r[model_field] if model_field else ''), r['condition']): r for r in read_csv(ref_path)}
        for new in read_csv(new_path):
            key = ((new[model_field] if model_field else ''), new['condition'])
            ref = ref_map[key]
            model = key[0] or ('fusion' if experiment == 'visual_fusion' else 'image_mlp')
            row = {'experiment': experiment, 'model': model, 'condition': new['condition']}
            # independent mean / SD from the recounted per-seed metrics
            for metric in METRICS:
                values = [recounted[(experiment, model, new['condition'], s)]['new'][metric] for s in SEEDS]
                row[f'{metric}_mean_new'] = float(new[f'{metric}_mean'])
                row[f'{metric}_std_new'] = float(new[f'{metric}_std'])
                row[f'{metric}_mean_ref'] = float(ref[f'{metric}_mean'])
                row[f'{metric}_std_ref'] = float(ref[f'{metric}_std'])
                row[f'{metric}_mean_diff'] = row[f'{metric}_mean_new'] - row[f'{metric}_mean_ref']
                row[f'{metric}_std_diff'] = row[f'{metric}_std_new'] - row[f'{metric}_std_ref']
                row[f'{metric}_mean_recount_ok'] = abs(statistics.mean(values) - row[f'{metric}_mean_new']) < 1e-12
                row[f'{metric}_std_recount_ok'] = abs(statistics.stdev(values) - row[f'{metric}_std_new']) < 1e-12
            agg_rows.append(row)
        table_summaries.append(compare_tables(f'{experiment}/aggregate.csv', ref_path, new_path,
                                              ([model_field] if model_field else []) + ['condition'], table_diff_rows))
    write_csv(out / '07_aggregate_mean_sd_comparison.csv', agg_rows)
    report['aggregates'] = {'records': len(agg_rows),
                            'max_abs_mean_diff': max(abs(r[f'{m}_mean_diff']) for r in agg_rows for m in METRICS),
                            'max_abs_std_diff': max(abs(r[f'{m}_std_diff']) for r in agg_rows for m in METRICS),
                            'all_mean_sd_recount_ok': all(r[f'{m}_{k}_recount_ok'] for r in agg_rows for m in METRICS for k in ('mean', 'std'))}

    # ---------- 5. other tables (clean checks, analysis outputs) ----------
    table_specs = [
        ('visual/clean_reference_comparison.csv', ref_visual / 'clean_reference_comparison.csv', new_visual / 'clean_reference_comparison.csv', ['seed']),
        ('visual/image_multimodal_comparison.csv', ref_visual / 'image_multimodal_comparison.csv', new_visual / 'image_multimodal_comparison.csv', ['seed', 'condition']),
        ('visual/image_multimodal_comparison_summary.csv', ref_visual / 'image_multimodal_comparison_summary.csv', new_visual / 'image_multimodal_comparison_summary.csv', ['condition']),
        ('visual/replacement_diagnostics.csv', ref_visual / 'replacement_diagnostics.csv', new_visual / 'replacement_diagnostics.csv', ['seed']),
        ('visual/analysis/verified_comparison.csv', ref_visual / 'analysis/verified_comparison.csv', new_visual / 'analysis/verified_comparison.csv', ['condition']),
        ('visual/analysis/historical_clean_prediction_drift.csv', ref_visual / 'analysis/historical_clean_prediction_drift.csv', new_visual / 'analysis/historical_clean_prediction_drift.csv', ['seed']),
        ('image_mlp/clean_reference_comparison.csv', ref_image / 'clean_reference_comparison.csv', new_image / 'clean_reference_comparison.csv', ['seed']),
        ('image_mlp/analysis/comparison.csv', ref_image_analysis / 'comparison.csv', new_image_analysis / 'comparison.csv', ['condition']),
        ('image_mlp/analysis/comparison_by_seed.csv', ref_image_analysis / 'comparison_by_seed.csv', new_image_analysis / 'comparison_by_seed.csv', ['condition', 'seed']),
        ('image_mlp/analysis/paired_correctness_by_class.csv', ref_image_analysis / 'paired_correctness_by_class.csv', new_image_analysis / 'paired_correctness_by_class.csv', ['condition', 'seed', 'true_label']),
        ('image_mlp/analysis/review_cases.csv', ref_image_analysis / 'review_cases.csv', new_image_analysis / 'review_cases.csv', ['case_id']),
        ('text/clean_reference_comparison.csv', ref_text / 'clean_reference_comparison.csv', new_text / 'clean_reference_comparison.csv', ['model', 'seed']),
        ('text/effective_text_changes.csv', ref_text / 'effective_text_changes.csv', new_text / 'effective_text_changes.csv', ['condition']),
        ('text/analysis/verified_comparison.csv', ref_text_analysis / 'verified_comparison.csv', new_text_analysis / 'verified_comparison.csv', ['model', 'condition']),
        ('text/analysis/clean_prediction_drift.csv', ref_text_analysis / 'clean_prediction_drift.csv', new_text_analysis / 'clean_prediction_drift.csv', ['seed']),
        ('text/analysis/review_cases.csv', ref_text_analysis / 'review_cases.csv', new_text_analysis / 'review_cases.csv', ['condition', 'outcome']),
    ]
    for name, ref_path, new_path, keys in table_specs:
        if ref_path.is_file() and new_path.is_file():
            table_summaries.append(compare_tables(name, ref_path, new_path, keys, table_diff_rows))
        else:
            table_summaries.append({'table': name, 'missing_ref': not ref_path.is_file(), 'missing_new': not new_path.is_file()})
    for name, ref_path, new_path in [('visual/replacement_summary.json', ref_visual / 'replacement_summary.json', new_visual / 'replacement_summary.json')]:
        a, b = json.loads(ref_path.read_text(encoding='utf-8')), json.loads(new_path.read_text(encoding='utf-8'))
        table_summaries.append({'table': name, 'bytes_identical': sha256(ref_path) == sha256(new_path),
                                'max_abs_numeric_diff': max(abs(float(a[k]) - float(b[k])) for k in a), 'keys_identical': list(a) == list(b)})
    write_csv(out / '08_table_comparison_summary.csv', table_summaries)
    write_csv(out / '09_table_cell_differences.csv', table_diff_rows)

    # ---------- 6. text: derived strings and freshly extracted features ----------
    import torch
    text_rows = []
    for condition in TEXT_CONDITIONS:
        ref_lines = (ref_text / f'texts/{condition}.jsonl').read_text(encoding='utf-8').splitlines()
        new_lines = (new_text / f'texts/{condition}.jsonl').read_text(encoding='utf-8').splitlines()
        ref_records, new_records = [json.loads(x) for x in ref_lines], [json.loads(x) for x in new_lines]
        ref_feat = torch.load(ref_text / f'features/{condition}.pt', map_location='cpu', weights_only=True)
        new_feat = torch.load(new_text / f'features/{condition}.pt', map_location='cpu', weights_only=True)
        diff = (ref_feat['features'] - new_feat['features']).abs()
        text_rows.append({'condition': condition,
            'jsonl_bytes_identical': sha256(ref_text / f'texts/{condition}.jsonl') == sha256(new_text / f'texts/{condition}.jsonl'),
            'records_ref': len(ref_records), 'records_new': len(new_records),
            'ids_order_match_dataset': [r['sample_id'] for r in new_records] == truth_ids == [r['sample_id'] for r in ref_records],
            'perturbed_text_identical': [r['perturbed_text'] for r in ref_records] == [r['perturbed_text'] for r in new_records],
            'all_detail_fields_identical': ref_records == new_records,
            'feature_ids_labels_match': ref_feat['sample_id'] == new_feat['sample_id'] == truth_ids and ref_feat['labels'].tolist() == new_feat['labels'].tolist() == truth_y,
            'feature_pt_bytes_identical': sha256(ref_text / f'features/{condition}.pt') == sha256(new_text / f'features/{condition}.pt'),
            'feature_tensor_equal': bool(torch.equal(ref_feat['features'], new_feat['features'])),
            'feature_max_abs_diff': float(diff.max()), 'feature_mean_abs_diff': float(diff.mean()),
            'condition_meta_equal': ref_feat['condition'] == new_feat['condition'],
            'protocol_fingerprint_equal': ref_feat['protocol_fingerprint'] == new_feat['protocol_fingerprint']})
    write_csv(out / '10_text_derived_strings_and_features.csv', text_rows)
    report['text_inputs'] = {'conditions': len(text_rows),
                             'all_perturbed_text_identical': all(r['perturbed_text_identical'] for r in text_rows),
                             'all_detail_fields_identical': all(r['all_detail_fields_identical'] for r in text_rows),
                             'feature_tensors_equal': sum(1 for r in text_rows if r['feature_tensor_equal']),
                             'max_feature_abs_diff': max(r['feature_max_abs_diff'] for r in text_rows)}

    # ---------- 7. manifests: settings that must be identical ----------
    manifest_rows = []
    for label, ref_dir, new_dir, keys in [
            ('visual', ref_visual, new_visual, ['completed', 'smoke', 'evaluation_scope', 'n_samples', 'seeds', 'conditions',
                'protocol_status', 'protocol_version', 'protocol_fingerprint', 'perturbation_seed', 'processor_fingerprint',
                'bundle_manifest_sha256', 'run_map_sha256', 'runner_sha256', 'repository_source_sha256', 'device', 'precision',
                'batch_size', 'checkpoints', 'text_cache_sha256', 'dataset_validation_metadata_sha256', 'text_input_unchanged',
                'training_performed', 'test_scored', 'clean_reference_tolerance', 'clean_reference_passed', 'quality_flags',
                'image_comparison_created', 'prediction_files', 'shared_prediction_files', 'repository_commit', 'versions']),
            ('image_mlp', ref_image, new_image, ['completed', 'smoke', 'n_samples', 'seeds', 'conditions', 'training_performed',
                'test_scored', 'clean_reference_passed', 'threshold', 'device', 'precision', 'batch_size', 'script_sha256',
                'checkpoints', 'bundle_manifest_sha256', 'fusion_manifest_sha256', 'dataset_validation_metadata_sha256',
                'protocol_fingerprint', 'processor_fingerprint', 'perturbation_seed', 'repository_source_sha256',
                'checkpoints_manifest_sha256', 'image_feature_sha256', 'versions']),
            ('text', ref_text, new_text, ['completed', 'smoke', 'n_samples', 'seeds', 'models', 'conditions', 'threshold', 'protocol',
                'protocol_sha256', 'protocol_fingerprint', 'training_performed', 'test_scored', 'clean_reference_passed', 'device',
                'precision', 'checkpoints', 'encoder_files_sha256', 'original_text_validation_sha256', 'bundle_manifest_sha256',
                'image_clean_features_sha256', 'dataset_validation_metadata_sha256', 'fusion_reference_manifest_sha256',
                'source_sha256', 'clean_feature_parity', 'encoder_source', 'versions'])]:
        a = json.loads((ref_dir / 'manifest.json').read_text(encoding='utf-8'))
        b = json.loads((new_dir / 'manifest.json').read_text(encoding='utf-8'))
        for key in keys:
            manifest_rows.append({'run': label, 'field': key, 'identical': a.get(key) == b.get(key),
                                  'reference': json.dumps(a.get(key), ensure_ascii=False)[:300],
                                  'new': json.dumps(b.get(key), ensure_ascii=False)[:300]})
        ref_out, new_out = a.get('output_sha256', {}), b.get('output_sha256', {})
        norm = lambda d: {k.replace('\\', '/'): v for k, v in d.items()}
        ref_out, new_out = norm(ref_out), norm(new_out)
        manifest_rows.append({'run': label, 'field': 'output_sha256 (normalised separators)',
                              'identical': ref_out == new_out,
                              'reference': f'{len(ref_out)} entries', 'new': f'{len(new_out)} entries; differing: ' +
                              ','.join(sorted(k for k in set(ref_out) | set(new_out) if ref_out.get(k) != new_out.get(k)))[:1000]})
    write_csv(out / '11_manifest_field_comparison.csv', manifest_rows)
    report['manifests'] = {'fields_compared': len(manifest_rows),
                           'fields_different': [f"{r['run']}.{r['field']}" for r in manifest_rows if not r['identical']]}

    # ---------- 8. compact table in the review_template layout ----------
    template_rows = []
    for r in metric_rows:
        template_rows.append({'model': r['model'], 'experiment': r['experiment'], 'seed': r['seed'], 'condition': r['condition'],
                              'macro_f1': r['macro_f1_new'], 'accuracy': r['accuracy_new'], 'f1_0': r['f1_0_new'],
                              'recall_0': r['recall_0_new'], 'precision_0': r['precision_0_new'], 'f1_1': r['f1_1_new'],
                              'tn': int(r['tn_new']), 'fp': int(r['fp_new']), 'fn': int(r['fn_new']), 'tp': int(r['tp_new']),
                              'max_abs_diff_vs_reference_all_metrics': max(abs(r[f'{m}_diff']) for m in METRICS),
                              'confusion_counts_identical': all(r[f'{c}_diff'] == 0 for c in COUNTS)})
    write_csv(out / '12_review_template_table_all_114.csv', template_rows)
    (out / 'comparison_summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
