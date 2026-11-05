"""Pinned text-noise validation of existing text/fusion MLPs; no training or Test."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_visual_handoff import load_adapter, sha256, verify_file
from evaluate_image_mlp_control import check_fusion_run
from src.evaluation.text_perturbations import fingerprint, perturb_text


def validate_text_head(checkpoint, fusion, seed):
    cfg = checkpoint['config']
    expected = {'seed': seed, 'model_name': 'distilbert_frozen_mlp_text_only',
        'modalities': ['text'], 'normalize_embeddings': True, 'threshold': .5,
        'fusion': {'input_dim': 768, 'hidden_dim': 512, 'dropout': .2, 'num_classes': 2}}
    if any(cfg.get(k) != v for k, v in expected.items()) or checkpoint.get('modalities') != ['text']:
        raise ValueError('Not the expected text-only MLP checkpoint')
    for key in ['text_model_id', 'text_revision', 'text_feature', 'text_max_length',
                'loss', 'optimizer', 'lr', 'weight_decay', 'batch_size', 'epochs']:
        if cfg.get(key) != fusion.get(key):
            raise ValueError(f'Text/fusion feature or training setting differs: {key}')
    if not math.isfinite(float(checkpoint['val_macro_f1'])):
        raise ValueError('Invalid saved clean reference')


def aggregate(rows, conditions, keys):
    result = []
    for model in ['text_mlp', 'fusion']:
        for condition in conditions:
            group = [r for r in rows if r['model'] == model and r['condition'] == condition['name']]
            if sorted(r['seed'] for r in group) != [42, 43, 44]:
                raise ValueError('Aggregation requires all three saved training seeds')
            row = {'model': model, 'condition': condition['name'], 'operation': condition['operation'],
                   'rate': condition['rate'], 'n_samples': group[0]['n'], 'n_seeds': 3}
            for key in keys:
                values = [r[key] for r in group]
                row[key+'_mean'], row[key+'_std'] = statistics.mean(values), statistics.stdev(values)
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT/'configs/robustness/text_v1_proposed.json')
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--fusion-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, choices=[8])
    args = parser.parse_args()
    for key in ['protocol', 'bundle', 'data', 'model_dir', 'fusion_run', 'out']:
        setattr(args, key, getattr(args, key).resolve())
    if args.out.exists() or any(args.out.is_relative_to(p) for p in [args.data, args.bundle, args.model_dir]):
        parser.error('Choose a fresh output directory outside input assets')
    import torch
    from src.data.dataset import load_split
    from src.data.preprocess import tokenize
    from src.features.feature_engineering import load_text_encoder, pool_text_features
    from src.models.multimodal_classifier import build_fusion_head
    from src.models.trainer import predict
    from src.evaluation.metrics import compute_metrics, get_confusion_matrix, predictions_frame

    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    required = {'schema_version': 1, 'split': 'validation', 'n_samples': 699,
        'training_seeds': [42, 43, 44], 'threshold': .5, 'image_condition': 'clean',
        'text_feature': 'first_token', 'max_length': 128, 'encoder_batch_size': 32,
        'encoder_device': 'cpu', 'tokenizer_class': 'BertTokenizer', 'do_lower_case': True}
    if any(protocol.get(k) != v for k, v in required.items()):
        raise ValueError('Unsupported text protocol or evaluation scope')
    conditions = protocol['conditions']
    names = [c['name'] for c in conditions]
    if len(names) != len(set(names)) or not names or names[0] != 'clean':
        raise ValueError('Protocol needs unique conditions beginning with clean')
    if any(not name.replace('_', '').isalnum() for name in names):
        raise ValueError('Unsafe condition name')
    adapter = load_adapter(args.bundle)
    bundle = adapter.check_bundle(args.bundle)
    previous = check_fusion_run(args.fusion_run, args.bundle, args.data, adapter)
    verify_file(args.model_dir/protocol['encoder_weights_file'], protocol['encoder_weights_sha256'])
    truth = load_split('validation', str(args.data))
    ids, texts = truth.sample_id.tolist(), truth.text_input.tolist()
    labels = torch.tensor(truth.sarcasm_binary.to_numpy(), dtype=torch.long)
    samples = adapter.read_csv(args.bundle/'sample_manifest.csv')
    if len(ids) != len(set(ids)) or len(ids) != 699 or ids != [r['sample_id'] for r in samples]:
        raise ValueError('Validation IDs differ from original visual evaluation')
    for row, text, label in zip(samples, texts, labels.tolist()):
        if (int(row['true_label']) != label
                or hashlib.sha256(text.encode('utf-8')).hexdigest() != row['text_input_sha256']):
            raise ValueError('Original text/labels differ from previous validation')
    image = adapter.check_feature_tensor(torch.load(args.bundle/'features/clean.pt',
        map_location='cpu', weights_only=True), bundle['conditions'][0], ids, labels, bundle, torch)
    text_root = ROOT/'data/processed/features/distilbert_first_token'
    meta = json.loads((text_root/'meta.json').read_text(encoding='utf-8'))
    verify_file(text_root/'validation.pt', meta['splits']['validation']['sha256'])
    old = torch.load(text_root/'validation.pt', map_location='cpu', weights_only=True)
    if old['sample_id'] != ids or not torch.equal(old['labels'], labels):
        raise ValueError('Original text cache IDs/labels differ')
    if any(meta.get(k) != protocol[v] for k, v in [('text_model_id', 'text_model_id'),
            ('text_revision_requested', 'text_revision'), ('text_feature', 'text_feature')]):
        raise ValueError('Protocol and original text encoder differ')
    with (ROOT/'docs/checkpoints_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        pins = {r['path']: r for r in csv.DictReader(stream)}
    heads, references, checkpoint_records = {}, {}, {}
    for model in ['text_mlp', 'fusion']:
        for seed in [42, 43, 44]:
            run_id = (f'20261016_distilbert_frozen_mlp_text_only_seed{seed}' if model == 'text_mlp'
                      else previous['checkpoints'][str(seed)]['run_id'])
            relative = f'checkpoints/multimodal/{run_id}/best.pt'
            pin = pins[relative]
            verify_file(ROOT/relative, pin['sha256'])
            checkpoint = torch.load(ROOT/relative, map_location='cpu', weights_only=True)
            cfg = checkpoint['config']
            if model == 'fusion':
                adapter.validate_checkpoint_config(cfg, checkpoint, seed)
            else:
                validate_text_head(checkpoint, previous['checkpoints'][str(seed)]['config'], seed)
            if (abs(float(pin['val_macro_f1'])-checkpoint['val_macro_f1']) > 1e-6
                    or int(pin['seed']) != seed or int(pin['best_epoch']) != checkpoint['epoch']):
                raise ValueError('Checkpoint and published reference differ')
            head = build_fusion_head(cfg).eval()
            head.load_state_dict(checkpoint['state_dict'], strict=True)
            if sum(p.numel() for p in head.parameters()) != int(pin['parameters']):
                raise ValueError('Head parameter count differs')
            heads[model, seed] = head
            references[model, seed] = checkpoint['val_macro_f1']
            checkpoint_records[f'{model}_seed{seed}'] = {'run_id': run_id, 'sha256': pin['sha256'],
                'epoch': checkpoint['epoch'], 'historical_clean_macro_f1': checkpoint['val_macro_f1'], 'config': cfg}
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    tokenizer, encoder = load_text_encoder(protocol, torch.device('cpu'), str(args.model_dir))
    if type(tokenizer).__name__ != protocol['tokenizer_class'] or not tokenizer.do_lower_case:
        raise ValueError('Tokenizer differs from original frozen encoder')
    n, smoke = args.limit or 699, args.limit is not None
    ids, texts, labels, image = ids[:n], texts[:n], labels[:n], image[:n]
    token_options = {'truncation': True, 'max_length': 128, 'padding': False}
    original_tokens = tokenizer(texts, **token_options)['input_ids']
    state = {'completed': False, 'smoke': smoke, 'n_samples': n, 'seeds': [42, 43, 44],
        'models': ['text_mlp', 'fusion'], 'conditions': conditions, 'threshold': .5,
        'protocol': protocol, 'protocol_sha256': sha256(args.protocol), 'protocol_fingerprint': fingerprint(protocol),
        'training_performed': False, 'test_scored': False, 'clean_reference_passed': None,
        'started_utc': datetime.now(timezone.utc).isoformat(), 'device': 'cpu', 'precision': 'float32; no autocast',
        'versions': adapter.package_versions(), 'checkpoints': checkpoint_records,
        'encoder_files_sha256': {p.name: sha256(p) for p in sorted(args.model_dir.iterdir()) if p.is_file()},
        'encoder_source': str(args.model_dir), 'original_text_validation_sha256': sha256(text_root/'validation.pt'),
        'bundle_manifest_sha256': sha256(args.bundle/'bundle_manifest.json'),
        'image_clean_features_sha256': sha256(args.bundle/'features/clean.pt'),
        'dataset_validation_metadata_sha256': sha256(args.data/'validation/metadata.csv'),
        'fusion_reference_manifest_sha256': sha256(args.fusion_run/'manifest.json'),
        'source_sha256': {p: sha256(ROOT/p) for p in [*previous['repository_source_sha256'],
            'src/evaluation/text_perturbations.py', 'scripts/evaluate_text_robustness.py']},
        'standard_deviation': 'sample SD across saved training seeds; ddof=1; one perturbation realization'}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'features').mkdir()
    (args.out/'texts').mkdir()
    rows, changes, clean_metrics, clean_probs, clean_checks = [], [], {}, {}, []
    try:
        for condition in conditions:
            t0 = time.perf_counter()
            name = condition['name']
            transformed, details = [], []
            for sid, text in zip(ids, texts):
                changed, detail = perturb_text(text, sid, condition, protocol)
                transformed.append(changed)
                details.append({'sample_id': sid, 'original_text': text, 'perturbed_text': changed,
                    'original_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                    'perturbed_text_sha256': hashlib.sha256(changed.encode()).hexdigest(), **detail})
            full_tokens = tokenizer(transformed, truncation=False, padding=False)['input_ids']
            used_tokens = tokenizer(transformed, **token_options)['input_ids']
            for i, detail in enumerate(details):
                detail.update(token_input_changed=used_tokens[i] != original_tokens[i],
                    tokens_untruncated=len(full_tokens[i]), truncated=len(full_tokens[i]) > 128)
            with (args.out/f'texts/{name}.jsonl').open('x', encoding='utf-8') as stream:
                for detail in details:
                    stream.write(json.dumps(detail, ensure_ascii=False)+'\n')
            chunks = []
            with torch.inference_mode():
                for start in range(0, n, 32):
                    enc = tokenize(tokenizer, transformed[start:start+32], 128)
                    hidden = encoder(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).last_hidden_state
                    chunks.append(pool_text_features(hidden, enc['attention_mask'], 'first_token').float().cpu())
            feature = torch.cat(chunks)
            if feature.shape != (n, 768) or not bool(torch.isfinite(feature).all()):
                raise ValueError('Invalid extracted text features')
            torch.save({'sample_id': ids, 'labels': labels, 'features': feature,
                'condition': condition, 'protocol_fingerprint': state['protocol_fingerprint'], 'smoke': smoke},
                args.out/f'features/{name}.pt')
            if name == 'clean':
                error = (feature-old['features'][:n]).abs()
                state['clean_feature_parity'] = {'max_abs_error': float(error.max()),
                    'mean_abs_error': float(error.mean()), 'max_abs_tolerance': 1e-4,
                    'passed': bool(error.max() <= 1e-4)}
                if not state['clean_feature_parity']['passed']:
                    raise ValueError('Fresh clean text features do not reproduce the original cache')
            total_units = sum(d['eligible_units'] for d in details)
            changes.append({'condition': name, 'operation': condition['operation'], 'rate': condition['rate'], 'n': n,
                'text_changed': sum(d['changed'] for d in details), 'token_input_changed': sum(d['token_input_changed'] for d in details),
                'truncated': sum(d['truncated'] for d in details), 'no_text': sum(d['output_is_no_text'] for d in details),
                'eligible_units': total_units, 'changed_units': sum(d['changed_units'] for d in details),
                'realized_rate_weighted': sum(d['changed_units'] for d in details)/total_units if total_units else 0.0})
            for (model, seed), head in heads.items():
                prob = predict(head, {'text': feature, 'image': image}, torch.device('cpu'), batch_size=256)
                adapter.validate_probability(prob, n, torch)
                pred = (prob >= .5).long()
                scores = compute_metrics(labels.numpy(), pred.numpy())
                cm = get_confusion_matrix(labels.numpy(), pred.numpy())
                if name == 'clean':
                    clean_metrics[model, seed], clean_probs[model, seed] = scores, prob
                    difference = abs(scores['macro_f1']-references[model, seed])
                    clean_checks.append({'model': model, 'seed': seed, 'reference': references[model, seed],
                        'fresh': scores['macro_f1'], 'absolute_difference': '' if smoke else difference,
                        'status': 'smoke_only' if smoke else ('passed' if difference <= .01 else 'failed')})
                before = clean_probs[model, seed]
                row = {'model': model, 'seed': seed, 'condition': name, 'operation': condition['operation'],
                    'rate': condition['rate'], 'n': n, **scores, 'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]),
                    'fn': int(cm[1, 0]), 'tp': int(cm[1, 1]),
                    **{'drop_'+k: clean_metrics[model, seed][k]-scores[k] for k in adapter.METRICS},
                    'flip_rate': float(((before >= .5) != (prob >= .5)).float().mean()),
                    'mean_abs_probability_change': float((prob-before).abs().mean()),
                    'mean_signed_probability_change': float((prob-before).mean())}
                rows.append(row)
                destination = args.out/f'predictions/{model}/{name}'
                destination.mkdir(parents=True, exist_ok=True)
                predictions_frame(ids, labels.numpy(), pred.numpy(), prob.numpy(),
                    checkpoint_records[f'{model}_seed{seed}']['config']['model_name'], 'validation', seed
                    ).to_csv(destination/f'seed{seed}.csv', index=False)
            if name == 'clean':
                adapter.save_csv(args.out/'clean_reference_comparison.csv', clean_checks)
                state['clean_reference_passed'] = None if smoke else all(c['status'] == 'passed' for c in clean_checks)
                if state['clean_reference_passed'] is False:
                    raise ValueError('Clean metric differs from saved reference by > 0.01; stop before noise')
            means = {model: statistics.mean(r['macro_f1'] for r in rows if r['model'] == model and r['condition'] == name)
                     for model in ['text_mlp', 'fusion']}
            print(f'{name:20s}: text={means["text_mlp"]:.6f} fusion={means["fusion"]:.6f}; '
                  f'token-changed={changes[-1]["token_input_changed"]}/{n}; {time.perf_counter()-t0:.1f}s', flush=True)
        keys = list(adapter.METRICS)+['drop_'+k for k in adapter.METRICS]+[
            'flip_rate', 'mean_abs_probability_change', 'mean_signed_probability_change']
        adapter.save_csv(args.out/'metrics.csv', rows)
        adapter.save_csv(args.out/'aggregate.csv', aggregate(rows, conditions, keys))
        adapter.save_csv(args.out/'effective_text_changes.csv', changes)
        verify_file(args.data/'validation/metadata.csv', state['dataset_validation_metadata_sha256'])
        state['completed'] = True
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        state['output_sha256'] = {p.relative_to(args.out).as_posix(): sha256(p)
            for p in sorted(args.out.rglob('*')) if p.is_file()}
        adapter.save_json(args.out/'manifest.json', state)


if __name__ == '__main__':
    main()
