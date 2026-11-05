"""Evaluate saved image-only MLP heads on the unchanged visual handoff.

This is a control experiment, not training or model selection. Test is never read.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

from evaluate_visual_handoff import ROOT, load_adapter, sha256, verify_file


def check_control_config(checkpoint, seed, fusion_config):
    cfg = checkpoint['config']
    expected = {'seed': seed, 'model_name': 'clip_frozen_mlp_image_only',
                'modalities': ['image'], 'threshold': 0.5,
                'normalize_embeddings': True, 'clip_model_id': 'openai/clip-vit-base-patch32',
                'clip_revision': '3d74acf', 'image_feature': 'pooler_output',
                'fusion': {'input_dim': 768, 'hidden_dim': 512, 'dropout': 0.2, 'num_classes': 2}}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Seed {seed}: not the pinned image-only MLP configuration')
    if checkpoint.get('modalities') != ['image']:
        raise ValueError('Checkpoint is not image only')
    for key in ['loss', 'optimizer', 'lr', 'weight_decay', 'batch_size', 'epochs',
                'normalize_embeddings', 'clip_model_id', 'clip_revision', 'image_feature']:
        if cfg.get(key) != fusion_config.get(key):
            raise ValueError(f'Image/fusion training or feature setting differs: {key}')
    for key in ['hidden_dim', 'dropout', 'num_classes']:
        if cfg['fusion'][key] != fusion_config['fusion'][key]:
            raise ValueError(f'Image/fusion MLP design differs: {key}')
    if not math.isfinite(float(checkpoint['val_macro_f1'])):
        raise ValueError('Non-finite checkpoint reference score')


def check_fusion_run(run, bundle, data, adapter):
    state = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    if (not state.get('completed') or state.get('smoke') or state.get('n_samples') != 699
            or not state.get('clean_reference_passed') or state.get('seeds') != [42, 43, 44]
            or state.get('training_performed') is not False or state.get('test_scored') is not False):
        raise ValueError('Fusion reference is not a completed compatible validation run')
    verify_file(bundle/'bundle_manifest.json', state['bundle_manifest_sha256'])
    verify_file(data/'validation/metadata.csv', state['dataset_validation_metadata_sha256'])
    if state['conditions'] != list(adapter.CONDITIONS):
        raise ValueError('Fusion reference uses different conditions')
    for relative, digest in state['output_sha256'].items():
        path = (run/relative).resolve()
        if not path.is_relative_to(run):
            raise ValueError('Unsafe fusion output path')
        verify_file(path, digest)
    for relative, digest in state['repository_source_sha256'].items():
        verify_file(ROOT/relative, digest)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--fusion-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, choices=[8])
    args = parser.parse_args()
    for key in ['bundle', 'data', 'fusion_run', 'out']:
        setattr(args, key, getattr(args, key).resolve())
    if args.out.exists() or args.out.is_relative_to(args.data) or args.out.is_relative_to(args.bundle):
        parser.error('Choose a fresh output directory outside the dataset and handoff')
    import torch
    from src.data.dataset import load_split
    from src.models.multimodal_classifier import build_fusion_head
    from src.models.trainer import predict
    from src.evaluation.metrics import compute_metrics, get_confusion_matrix, predictions_frame

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    adapter = load_adapter(args.bundle)
    bundle = adapter.check_bundle(args.bundle)
    previous = check_fusion_run(args.fusion_run, args.bundle, args.data, adapter)
    truth = load_split('validation', str(args.data))
    ids = truth['sample_id'].tolist()
    labels = torch.tensor(truth['sarcasm_binary'].to_numpy(), dtype=torch.long)
    sample_rows = adapter.read_csv(args.bundle/'sample_manifest.csv')
    if (len(ids) != len(set(ids)) or len(ids) != 699
            or ids != [r['sample_id'] for r in sample_rows]
            or labels.tolist() != [int(r['true_label']) for r in sample_rows]):
        raise ValueError('Validation IDs or labels do not match handoff')
    features = {}
    for condition in adapter.CONDITIONS:
        path = args.bundle/f"features/{condition['name']}.pt"
        payload = torch.load(path, map_location='cpu', weights_only=True)
        features[condition['name']] = adapter.check_feature_tensor(
            payload, condition, ids, labels, bundle, torch)
    with (ROOT/'docs/checkpoints_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        pins = {r['path']: r for r in csv.DictReader(stream)}
    heads, checkpoint_records = {}, {}
    for seed in [42, 43, 44]:
        run_id = f'20261016_clip_frozen_mlp_image_only_seed{seed}'
        relative = f'checkpoints/multimodal/{run_id}/best.pt'
        pin = pins[relative]
        path = ROOT/relative
        verify_file(path, pin['sha256'])
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        check_control_config(checkpoint, seed, previous['checkpoints'][str(seed)]['config'])
        if (int(pin['seed']) != seed or int(pin['best_epoch']) != checkpoint['epoch']
                or abs(float(pin['val_macro_f1'])-checkpoint['val_macro_f1']) > 1e-6):
            raise ValueError('Checkpoint and published manifest reference differ')
        head = build_fusion_head(checkpoint['config']).eval()
        head.load_state_dict(checkpoint['state_dict'], strict=True)
        count = sum(p.numel() for p in head.parameters())
        if count != int(pin['parameters']):
            raise ValueError('Parameter count differs from pinned manifest')
        heads[seed] = head
        checkpoint_records[str(seed)] = {'run_id': run_id, 'sha256': pin['sha256'],
            'epoch': checkpoint['epoch'], 'config': checkpoint['config'],
            'parameter_count': count, 'historical_clean_macro_f1': checkpoint['val_macro_f1']}
    smoke, n = args.limit is not None, args.limit or 699
    state = {'completed': False, 'smoke': smoke, 'n_samples': n, 'seeds': [42, 43, 44],
        'conditions': list(adapter.CONDITIONS), 'training_performed': False, 'test_scored': False,
        'clean_reference_passed': None, 'threshold': 0.5, 'device': 'cpu',
        'precision': 'float32; no autocast', 'batch_size': 256,
        'started_utc': datetime.now(timezone.utc).isoformat(), 'versions': adapter.package_versions(),
        'script_sha256': sha256(Path(__file__)), 'checkpoints': checkpoint_records,
        'bundle_manifest_sha256': sha256(args.bundle/'bundle_manifest.json'),
        'fusion_manifest_sha256': sha256(args.fusion_run/'manifest.json'),
        'dataset_validation_metadata_sha256': sha256(args.data/'validation/metadata.csv'),
        'protocol_fingerprint': bundle['protocol_fingerprint'], 'protocol_status': bundle['protocol_status'],
        'processor_fingerprint': bundle['processor_fingerprint'], 'perturbation_seed': 2026,
        'repository_source_sha256': previous['repository_source_sha256'],
        'checkpoints_manifest_sha256': sha256(ROOT/'docs/checkpoints_manifest.csv'),
        'image_feature_sha256': {name: sha256(args.bundle/f'features/{name}.pt') for name in features},
        'same_mlp_design_not_equal_parameter_count': True,
        'standard_deviation': 'sample SD across three saved training seeds (ddof=1)'}
    args.out.mkdir(parents=True, exist_ok=False)
    rows, clean, checks = [], {}, []
    metric_keys = list(adapter.METRICS)
    try:
        for condition in adapter.CONDITIONS:
            name = condition['name']
            destination = args.out/'predictions'/name
            destination.mkdir(parents=True)
            for seed, head in heads.items():
                probability = predict(head, {'image': features[name][:n]}, torch.device('cpu'), batch_size=256)
                adapter.validate_probability(probability, n, torch)
                pred = (probability >= 0.5).long()
                metrics = compute_metrics(labels[:n].numpy(), pred.numpy())
                cm = get_confusion_matrix(labels[:n].numpy(), pred.numpy())
                if name == 'clean':
                    clean[seed] = metrics
                    reference = checkpoint_records[str(seed)]['historical_clean_macro_f1']
                    difference = abs(metrics['macro_f1']-reference)
                    checks.append({'seed': seed, 'reference': reference, 'fresh': metrics['macro_f1'],
                        'absolute_difference': '' if smoke else difference, 'tolerance': 0.01,
                        'status': 'smoke_only' if smoke else ('passed' if difference <= 0.01 else 'failed')})
                rows.append({'seed': seed, 'condition': name, 'perturbation': condition['perturbation'],
                    'severity': condition['severity'], 'n': n, **metrics,
                    'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]), 'fn': int(cm[1, 0]), 'tp': int(cm[1, 1]),
                    **{'drop_'+k: clean[seed][k]-metrics[k] for k in metric_keys}})
                predictions_frame(ids[:n], labels[:n].numpy(), pred.numpy(), probability.numpy(),
                    'clip_frozen_mlp_image_only', 'validation', seed).to_csv(destination/f'seed{seed}.csv', index=False)
                print(f'{name:16s} seed {seed}: Macro-F1={metrics["macro_f1"]:.6f} F1_0={metrics["f1_0"]:.6f}', flush=True)
            if name == 'clean':
                adapter.save_csv(args.out/'clean_reference_comparison.csv', checks)
                state['clean_reference_passed'] = None if smoke else all(c['status'] == 'passed' for c in checks)
                if state['clean_reference_passed'] is False:
                    raise ValueError('Clean differs from saved reference by > 0.01. Stop before perturbation comparison.')
        adapter.save_csv(args.out/'metrics.csv', rows)
        adapter.save_csv(args.out/'aggregate.csv', adapter.aggregate(
            rows, adapter.CONDITIONS, metric_keys+['drop_'+k for k in metric_keys]))
        verify_file(args.data/'validation/metadata.csv', state['dataset_validation_metadata_sha256'])
        state['completed'] = True
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        state['output_sha256'] = {p.relative_to(args.out).as_posix(): sha256(p)
            for p in sorted(args.out.rglob('*')) if p.is_file()}
        adapter.save_json(args.out/'manifest.json', state)


if __name__ == '__main__':
    main()
