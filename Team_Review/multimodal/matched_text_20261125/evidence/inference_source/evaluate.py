"""Run unchanged frozen heads on the text team's exact saved validation strings."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, BertTokenizer

from .common import REVIEW, SEEDS, CONDITIONS, aligned, canonical_inputs, condition_fields, read_csv, save_json, sha, verify


class FrozenHead(nn.Module):
    """Exact shipped head, including state_dict names and [text | image] order."""
    def __init__(self, cfg):
        super().__init__()
        self.modalities = tuple(m for m in ('text', 'image') if m in cfg['modalities'])
        if cfg['fusion'] != dict(input_dim=768 * len(self.modalities), hidden_dim=512, dropout=0.2, num_classes=2):
            raise ValueError('Unexpected head architecture')
        if cfg['normalize_embeddings'] is not True or cfg['threshold'] != .5:
            raise ValueError('Unexpected normalization or threshold')
        self.classifier = nn.Sequential(nn.Linear(768 * len(self.modalities), 512), nn.ReLU(), nn.Dropout(.2), nn.Linear(512, 2))

    def forward(self, text, image):
        features = {'text': text, 'image': image}
        return self.classifier(torch.cat([F.normalize(features[m], dim=-1) for m in self.modalities], dim=-1))


def load_feature(path, ids, labels):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if obj['sample_id'] != ids or not np.array_equal(obj['labels'].numpy(), labels):
        raise ValueError(f'Feature ID/label mismatch: {path}')
    features = obj['features']
    if features.shape != (699, 768) or not torch.isfinite(features).all():
        raise ValueError(f'Invalid features: {path}')
    return features


def run(args):
    args.handoff = args.handoff.resolve()
    args.data = args.data.resolve()
    args.out = args.out.resolve()
    if args.out == args.data or args.out.is_relative_to(args.data) or args.out == args.handoff or args.out.is_relative_to(args.handoff):
        raise ValueError('Output must not be inside immutable assets/dataset')
    if args.out.exists():
        raise FileExistsError(f'Choose a new output directory: {args.out}')
    contract = json.loads((REVIEW / 'asset_contract.json').read_text(encoding='utf-8'))
    verify(REVIEW / 'inputs/sources.json', contract['source_snapshot_sha256'])
    sources = json.loads((REVIEW / 'inputs/sources.json').read_text(encoding='utf-8'))
    for rel, record in sources.items():
        verify(REVIEW / 'inputs' / rel, record['sha256'])
    for rel, digest in contract['assets'].items():
        verify(args.handoff / rel, digest)
    metadata = args.data / 'validation/metadata.csv'
    verify(metadata, contract['validation_metadata_sha256'])
    ids, labels, texts = canonical_inputs(REVIEW / 'inputs/canonical.csv', read_csv(metadata))
    n = 8 if args.smoke else 699
    image = load_feature(args.handoff / 'assets/image_visual_handoff/features/clean.pt', ids, labels)[:n]
    old_text = load_feature(args.handoff / 'repo/data/processed/features/distilbert_first_token/validation.pt', ids, labels)[:n]
    manifest = read_csv(args.handoff / 'repo/docs/checkpoints_manifest.csv')
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    heads, checkpoint_info = {}, {}
    for name, model in [('fusion', 'distilbert_clip_frozen'), ('text_mlp', 'distilbert_frozen_mlp_text_only')]:
        for seed in SEEDS:
            row = manifest[(manifest.model_name == model) & (manifest.seed == seed) & ~manifest.run_id.str.contains('rerun|reproduction')]
            if len(row) != 1:
                raise ValueError('Ambiguous checkpoint')
            record = row.iloc[0]
            checkpoint = torch.load(args.handoff / 'repo' / record.path, map_location='cpu', weights_only=True)
            cfg = checkpoint['config']
            if cfg['seed'] != seed or cfg['model_name'] != model or cfg['text_feature'] != 'first_token' or cfg['text_max_length'] != 128 or cfg['text_revision'] != '1c4513b2eedbda136f57676a34eea67aba266e5c':
                raise ValueError('Unexpected checkpoint config')
            head = FrozenHead(cfg).eval()
            head.load_state_dict(checkpoint['state_dict'], strict=True)
            heads[name, seed] = head
            checkpoint_info[f'{name}_{seed}'] = dict(path=record.path, sha256=record.sha256, config=cfg)
    modeldir = args.handoff / 'assets/distilbert'
    tokenizer = BertTokenizer.from_pretrained(modeldir, local_files_only=True, do_lower_case=True)
    encoder = AutoModel.from_pretrained(modeldir, local_files_only=True).eval().to('cpu')
    encoder.requires_grad_(False)
    args.out.mkdir(parents=True, exist_ok=False)
    state = dict(schema=1, started_utc=datetime.now(timezone.utc).isoformat(), completed=False,
        smoke=args.smoke, n_samples=n, split='validation', training_performed=False, test_scored=False,
        protocol='text_team_saved_strings_3a49aa8_seed2026', protocol_sha256=sha(REVIEW / 'inputs/text_protocol.json'),
        canonical_csv_sha256=sha(REVIEW / 'inputs/canonical.csv'), asset_contract_sha256=sha(REVIEW / 'asset_contract.json'),
        encoder_device='cpu', encoder_dtype='float32', batch_size=32, tokenizer_class='BertTokenizer',
        max_length=128, pooling='first_token', torch_threads=4, threshold=.5, checkpoints=checkpoint_info,
        environment={k: importlib.metadata.version(k) for k in ['torch', 'transformers', 'numpy', 'pandas', 'scikit-learn', 'matplotlib', 'Pillow']},
        python=sys.version, platform=platform.platform(), code_sha256={name:sha(Path(__file__).parent/name) for name in ['__init__.py','common.py','evaluate.py']},
        command=sys.argv, clean_checks=[])
    clean_tokens = tokenizer(texts['clean'][:n], truncation=True, max_length=128)['input_ids']
    (args.out/'inference_source').mkdir()
    for name in state['code_sha256']:
        (args.out/'inference_source'/name).write_bytes((Path(__file__).parent/name).read_bytes())
    changes = []
    try:
        for condition in CONDITIONS:
            start = time.perf_counter()
            current = texts[condition][:n]
            chunks = []
            with torch.inference_mode():
                for pos in range(0, n, 32):
                    tokens = tokenizer(current[pos:pos+32], padding=True, truncation=True, max_length=128, return_tensors='pt')
                    chunks.append(encoder(input_ids=tokens['input_ids'], attention_mask=tokens['attention_mask']).last_hidden_state[:, 0].float().cpu())
                feature = torch.cat(chunks)
                if feature.shape != (n, 768) or not torch.isfinite(feature).all():
                    raise ValueError('Invalid extracted features')
                if condition == 'clean':
                    max_error = float((feature - old_text).abs().max())
                    state['clean_feature_max_abs_error'] = max_error
                    if max_error > 1e-4:
                        raise ValueError('Clean encoder parity failed')
                destination = args.out / 'features'
                destination.mkdir(exist_ok=True)
                torch.save(dict(sample_id=ids[:n], labels=torch.tensor(labels[:n]), features=feature, condition=condition), destination / f'{condition}.pt')
                tokens_trunc = tokenizer(current, truncation=True, max_length=128)['input_ids']
                tokens_full = tokenizer(current, truncation=False)['input_ids']
                changes.append(dict(condition=condition, n=n,
                    n_unchanged=sum(a==b for a,b in zip(current,texts['clean'][:n])),
                    n_token_unchanged=sum(a==b for a,b in zip(tokens_trunc,clean_tokens)),
                    n_truncated=sum(len(t)>128 for t in tokens_full), **condition_fields(condition)))
                for (name, seed), head in heads.items():
                    prob = torch.cat([head(feature[i:i+256], image[i:i+256]).softmax(-1)[:,1] for i in range(0,n,256)]).numpy()
                    pred = (prob >= .5).astype(int)
                    if not np.isfinite(prob).all() or not ((0 <= prob) & (prob <= 1)).all():
                        raise ValueError('Invalid probability')
                    if condition == 'clean':
                        ref = REVIEW / 'inputs' / (f'visual/fusion/clean/seed{seed}.csv' if name=='fusion' else f'text_mlp_clean_seed{seed}.csv')
                        frame = aligned(read_csv(ref), ids, labels).iloc[:n]
                        delta = float(np.max(np.abs(prob-frame.probability_1.to_numpy())))
                        differences = int((pred!=frame.predicted_label.to_numpy()).sum())
                        state['clean_checks'].append(dict(model=name, seed=seed, label_differences=differences, max_probability_difference=delta))
                        if differences or delta > 1e-4:
                            raise ValueError('Clean prediction parity failed')
                    ck = checkpoint_info[f'{name}_{seed}']
                    out = pd.DataFrame(dict(sample_id=ids[:n], true_label=labels[:n], predicted_label=pred,
                        probability_1=prob, model_name=ck['config']['model_name'], model=name, split='validation',
                        seed=seed, condition=condition, **condition_fields(condition),
                        protocol=state['protocol'], protocol_sha256=state['protocol_sha256'], checkpoint_sha256=ck['sha256'],
                        input_text_sha256=[hashlib.sha256(t.encode('utf-8')).hexdigest() for t in current]))
                    target = args.out / f'predictions/{name}/{condition}/seed{seed}.csv'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    out.to_csv(target, index=False, float_format='%.10g')
            pd.DataFrame(changes).to_csv(args.out / 'effective_text_changes.csv', index=False)
            print(f'{condition}: {n} samples x 6 heads; unchanged={changes[-1]["n_unchanged"]}; {time.perf_counter()-start:.1f}s', flush=True)
        verify(metadata, contract['validation_metadata_sha256'])
        state['completed'] = True
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        state['output_sha256'] = {p.relative_to(args.out).as_posix():sha(p) for p in sorted(args.out.rglob('*')) if p.is_file() and p.name!='manifest.json'}
        save_json(args.out / 'manifest.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='8 validation samples; never report as full results')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
