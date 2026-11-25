from __future__ import annotations

import hashlib
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'Team_Review/multimodal/matched_text_20261125'
SEEDS = (42, 43, 44)
KINDS = ('char_delete', 'char_substitute', 'word_delete')
CONDITIONS = ['clean'] + [f'{k}_{r}pct' for k in KINDS for r in (5, 10, 20)]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def read_csv(path):
    path=Path(path)
    if not path.exists() and Path(str(path)+'.gz').exists():
        path=Path(str(path)+'.gz')
    return pd.read_csv(path, keep_default_na=False)


def verify(path, expected):
    path=Path(path)
    if not path.exists() and Path(str(path)+'.gz').exists():
        with gzip.open(str(path)+'.gz','rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
    else:
        actual=sha(path)
    if actual != expected:
        raise ValueError(f'SHA256 mismatch: {path}')


def aligned(frame, ids, labels, label='true_label'):
    if frame.sample_id.duplicated().any() or set(frame.sample_id) != set(ids):
        raise ValueError('Missing, duplicated or unexpected sample IDs')
    frame = frame.set_index('sample_id').loc[ids].reset_index()
    if not np.array_equal(frame[label].astype(int).to_numpy(), labels):
        raise ValueError('Label mismatch')
    return frame


def canonical_inputs(path, metadata):
    """Use the text team's saved strings verbatim; never regenerate or strip them."""
    ids = metadata.sample_id.tolist()
    labels = metadata.sarcasm_binary.astype(int).to_numpy()
    if len(ids) != 699 or len(set(ids)) != 699 or set(labels) != {0, 1}:
        raise ValueError('Expected the fixed 699-sample validation split')
    original = metadata.text_input.tolist()
    # Current split has no missing text. Future missing-text changes need a new protocol.
    if any(not isinstance(t, str) or not t.strip() for t in original):
        raise ValueError('Missing text requires explicit protocol review')
    frame = read_csv(path)
    expected = {(k, r / 100) for k in KINDS for r in (5, 10, 20)}
    if set(zip(frame.perturbation, frame.rate.astype(float))) != expected or len(frame) != 6291:
        raise ValueError('Expected exactly nine canonical conditions and 6291 rows')
    if set(frame.perturb_seed.astype(int)) != {2026}:
        raise ValueError('Perturbation seed mismatch')
    texts = {'clean': original}
    for kind, rate in sorted(expected):
        group = aligned(frame[(frame.perturbation == kind) & (frame.rate.astype(float) == rate)], ids, labels)
        if group.original_text.tolist() != original:
            raise ValueError('Canonical original_text differs from dataset')
        texts[f'{kind}_{round(rate * 100)}pct'] = group.perturbed_text.tolist()
    return ids, labels, texts


def condition_fields(condition):
    if condition == 'clean':
        return dict(perturbation='clean', severity=0, rate=0.0, perturbation_seed=2026)
    kind, severity = condition.rsplit('_', 1)
    rate = int(severity.removesuffix('pct')) / 100
    return dict(perturbation=kind, severity=rate, rate=rate, perturbation_seed=2026)


def f1(y, pred):
    """Binary macro-F1, explicit labels [0,1], zero_division=0; supports batches."""
    scores = []
    for label in (0, 1):
        tp = ((y == label) & (pred == label)).sum(axis=-1)
        den = (y == label).sum(axis=-1) + (pred == label).sum(axis=-1)
        scores.append(np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0))
    return (scores[0] + scores[1]) / 2


def bootstrap_scores(y, predictions, indices):
    """Mean per-training-seed F1, not pooled labels or a majority-vote model."""
    result = np.zeros(len(indices))
    for pred in np.atleast_2d(predictions):
        for start in range(0, len(indices), 200):
            ix = indices[start:start + 200]
            result[start:start + 200] += f1(y[ix], pred[ix])
    return result / len(np.atleast_2d(predictions))
