"""Run the image team's unchanged visual adapter after pinned-asset verification.

No downloads, encoder extraction, training, threshold tuning, or Test scoring.
The handoff directory is kept outside Git and remains byte-for-byte unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_file(path, expected):
    if not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError(f'Invalid expected SHA256 for {path}')
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    return actual


def verify_reference(reference, checkpoint, seed):
    cfg = checkpoint['config']
    expected = {'seed': seed, 'split': 'validation', 'threshold': 0.5,
                'model_name': cfg['model_name']}
    if any(reference.get(key) != value for key, value in expected.items()):
        raise ValueError(f'seed {seed}: wrong historical metric reference')
    score, saved = float(reference['macro_f1']), float(checkpoint['val_macro_f1'])
    if not math.isfinite(score) or not math.isfinite(saved) or abs(score - saved) > 1e-6:
        raise ValueError(f'seed {seed}: historical metric and checkpoint disagree')


def load_adapter(bundle):
    path = bundle / 'evaluate_multimodal_visual.py'
    spec = importlib.util.spec_from_file_location('visual_handoff_adapter', path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def verify_assets(args, adapter):
    import torch
    from src.features.cache import load_text_features

    adapter.check_bundle(args.bundle)
    with (ROOT / 'docs/checkpoints_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        expected_checkpoints = {row['path']: row for row in csv.DictReader(stream)}
    run_map = json.loads((args.bundle / 'multimodal_runs.json').read_text(encoding='utf-8'))
    if set(run_map) != {'42', '43', '44'}:
        raise ValueError('Expected exactly training seeds 42, 43, 44')
    text_reference = ROOT / 'outputs/multimodal/20261016_distilbert_clip_seed42/config.json'
    recorded = json.loads(text_reference.read_text(encoding='utf-8'))
    text_meta = json.loads((args.text_features / 'meta.json').read_text(encoding='utf-8'))
    for key in ['text_model_id', 'text_revision_requested', 'text_feature', 'max_length',
                'text_weights_sha256', 'tokenizer', 'do_lower_case']:
        if text_meta.get(key) != recorded['text_feature_meta'].get(key):
            raise ValueError(f'Text cache provenance mismatch: {key}')
    expected_text = recorded['text_feature_meta']['splits']['validation']['sha256']
    text_hash = verify_file(args.text_features / 'validation.pt', expected_text)
    verified = {}
    for seed_string, run_id in sorted(run_map.items()):
        seed = int(seed_string)
        if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
            raise ValueError('Unsafe run ID')
        relative = f'checkpoints/multimodal/{run_id}/best.pt'
        entry = expected_checkpoints[relative]
        if int(entry['seed']) != seed:
            raise ValueError('Checkpoint manifest seed mismatch')
        checkpoint_path = ROOT / relative
        digest = verify_file(checkpoint_path, entry['sha256'])
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        adapter.validate_checkpoint_config(checkpoint['config'], checkpoint, seed)
        reference_path = ROOT / f'outputs/multimodal/{run_id}/metrics_validation.json'
        reference = json.loads(reference_path.read_text(encoding='utf-8'))
        verify_reference(reference, checkpoint, seed)
        ids, _, labels = load_text_features(args.text_features, 'validation', checkpoint['config'], str(args.data))
        if len(ids) != 699 or len(labels) != 699:
            raise ValueError('Incomplete original text validation cache')
        verified[seed_string] = {'run_id': run_id, 'checkpoint_sha256': digest,
                                 'historical_metrics_sha256': sha256(reference_path)}
    return {'verified': True, 'checkpoint_source': 'docs/checkpoints_manifest.csv',
            'checkpoints_manifest_sha256': sha256(ROOT / 'docs/checkpoints_manifest.csv'),
            'text_reference_config_sha256': sha256(text_reference),
            'text_validation_sha256': text_hash, 'checkpoints': verified,
            'wrapper_sha256': sha256(Path(__file__)), 'training_performed': False,
            'test_scored': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--text-features', type=Path,
                        default=ROOT / 'data/processed/features/distilbert_first_token')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'mps'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    for name in ['bundle', 'data', 'text_features', 'out']:
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.out.exists():
        parser.error('Output already exists. Choose a new directory.')
    if args.out.is_relative_to(args.data):
        parser.error('Outputs must not be written inside the original dataset.')
    try:
        adapter = load_adapter(args.bundle)
        report = verify_assets(args, adapter)
        print('ASSETS VERIFIED: 3 pinned checkpoints and the original 699-row text cache.', flush=True)
        if args.check_only:
            print(json.dumps(report, indent=2))
            return 0
        forwarded = ['--repo', str(ROOT), '--bundle', str(args.bundle), '--data', str(args.data),
                     '--text-features', str(args.text_features), '--out', str(args.out),
                     '--device', args.device, '--batch-size', str(args.batch_size)]
        if args.limit is not None:
            forwarded.extend(['--limit', str(args.limit)])
        try:
            adapter.run(adapter.arguments(forwarded))
        finally:
            if args.out.is_dir():
                with (args.out / 'asset_verification.json').open('x', encoding='utf-8') as stream:
                    json.dump(report, stream, indent=2)
                    stream.write('\n')
        return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
