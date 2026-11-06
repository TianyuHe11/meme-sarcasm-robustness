"""Independent input-side checks: 699 validation IDs/order/labels everywhere, class balance, threshold 0.5.

Read-only. Checks the shared dataset, the handoff's sample manifest, donor map, original text cache,
the 8 shared image-feature caches, the 9 pinned checkpoints, and (optionally) a fresh run's text features.
Writes a JSON report to --out (must not exist).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--new-text-features', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    handoff, data = args.handoff.resolve(), args.data.resolve()
    repo, bundle = handoff / 'repo', handoff / 'assets/image_visual_handoff'
    report = {}

    truth = read_csv(data / 'validation/metadata.csv')
    ids = [r['sample_id'] for r in truth]
    y = [int(r['sarcasm_binary']) for r in truth]
    report['dataset'] = {'rows': len(ids), 'unique_ids': len(set(ids)), 'first_id': ids[0], 'last_id': ids[-1],
                         'ids_are_validation_000000_to_000698_in_order': ids == [f'validation_{i:06d}' for i in range(699)],
                         'class_0_not_sarcastic': y.count(0), 'class_1_sarcastic': y.count(1),
                         'split_column_values': sorted({r['split'] for r in truth}),
                         'sarcasm_binary_consistent_with_sarcasm_text': all(
                             (r['sarcasm'] == 'not_sarcastic') == (r['sarcasm_binary'] == '0') for r in truth)}
    for split in ('train', 'test'):
        rows = read_csv(data / f'{split}/metadata.csv')
        report['dataset'][f'{split}_rows'] = len(rows)
        report['dataset'][f'{split}_overlaps_validation_ids'] = len(set(r['sample_id'] for r in rows) & set(ids))

    sample_manifest = read_csv(bundle / 'sample_manifest.csv')
    report['sample_manifest'] = {'rows': len(sample_manifest),
                                 'ids_order_match_dataset': [r['sample_id'] for r in sample_manifest] == ids,
                                 'labels_match_dataset': [int(r['true_label']) for r in sample_manifest] == y}
    donors = read_csv(bundle / 'donor_map.csv')
    donor_by_id = {r['sample_id']: r['donor_sample_id'] for r in donors}
    report['donor_map'] = {'rows': len(donors), 'is_permutation_of_ids': sorted(donor_by_id.values()) == sorted(ids) and set(donor_by_id) == set(ids),
                           'no_self_donor': all(k != v for k, v in donor_by_id.items())}

    cache = torch.load(repo / 'data/processed/features/distilbert_first_token/validation.pt', map_location='cpu', weights_only=True)
    report['original_text_cache'] = {'ids_order_match_dataset': cache['sample_id'] == ids,
                                     'labels_match_dataset': cache['labels'].tolist() == y,
                                     'feature_shape': list(cache['features'].shape), 'dtype': str(cache['features'].dtype)}

    features = {}
    for path in sorted((bundle / 'features').glob('*.pt')):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        features[path.stem] = {'ids_order_match_dataset': payload['sample_id'] == ids,
                               'labels_match_dataset': payload['labels'].tolist() == y,
                               'shape': list(payload['features'].shape), 'dtype': str(payload['features'].dtype),
                               'finite': bool(torch.isfinite(payload['features']).all()),
                               'condition': payload.get('condition'), 'perturbation_seed': payload.get('perturbation_seed'),
                               'smoke': payload.get('smoke')}
    report['image_feature_caches'] = features

    checkpoints = {}
    for path in sorted((repo / 'checkpoints/multimodal').glob('*/best.pt')):
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        cfg = ckpt['config']
        checkpoints[path.parent.name] = {'threshold': cfg.get('threshold'), 'seed': cfg.get('seed'),
                                         'model_name': cfg.get('model_name'), 'modalities': ckpt.get('modalities', cfg.get('modalities')),
                                         'epoch': ckpt.get('epoch'), 'val_macro_f1': ckpt.get('val_macro_f1')}
    report['checkpoints'] = checkpoints
    report['all_checkpoint_thresholds_0p5'] = all(c['threshold'] == 0.5 for c in checkpoints.values())

    if args.new_text_features:
        new = {}
        for path in sorted(args.new_text_features.resolve().glob('*.pt')):
            payload = torch.load(path, map_location='cpu', weights_only=True)
            new[path.stem] = {'ids_order_match_dataset': payload['sample_id'] == ids,
                              'labels_match_dataset': payload['labels'].tolist() == y,
                              'shape': list(payload['features'].shape), 'smoke': payload.get('smoke')}
        report['new_text_feature_caches'] = new

    checks = [report['dataset']['rows'] == 699, report['dataset']['unique_ids'] == 699,
              report['sample_manifest']['ids_order_match_dataset'], report['sample_manifest']['labels_match_dataset'],
              report['donor_map']['is_permutation_of_ids'], report['donor_map']['no_self_donor'],
              report['original_text_cache']['ids_order_match_dataset'], report['original_text_cache']['labels_match_dataset'],
              all(f['ids_order_match_dataset'] and f['labels_match_dataset'] for f in features.values()),
              report['all_checkpoint_thresholds_0p5']]
    if args.new_text_features:
        checks.append(all(f['ids_order_match_dataset'] and f['labels_match_dataset'] for f in report['new_text_feature_caches'].values()))
    report['all_checks_passed'] = all(checks)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('image_feature_caches', 'checkpoints', 'new_text_feature_caches')}, indent=2, ensure_ascii=False))
    print('checkpoints:', json.dumps(checkpoints, indent=1))
    print('all_checks_passed =', report['all_checks_passed'])


if __name__ == '__main__':
    main()
