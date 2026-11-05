"""Portable verification/audit/smoke/full entry point for the dated handoff ZIP.

The archive contains repo/ and assets/; each reviewer supplies the unchanged dataset.
Every rerun goes into a fresh directory outside both the archive and dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_handoff(root):
    manifest = json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or manifest.get('contains_full_dataset') is not False:
        raise ValueError('Unsupported handoff manifest')
    files = manifest.get('files_sha256', {})
    required = ['repo/scripts/evaluate_visual_handoff.py', 'repo/scripts/evaluate_text_robustness.py',
        'assets/image_visual_handoff/bundle_manifest.json', 'assets/distilbert/model.safetensors',
        'repo/data/processed/features/distilbert_first_token/validation.pt']
    if any(path not in files for path in required):
        raise ValueError('Handoff is missing required code or assets')
    for relative, expected in files.items():
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Unsafe/missing handoff member: {relative}')
        if sha256(path) != expected:
            raise ValueError(f'Handoff SHA256 mismatch: {relative}')
    print(f'VERIFIED: {len(files)} files; code revision {manifest["code_revision"]}', flush=True)
    return manifest


def check_destination(out, root, data):
    if out.exists() or out.is_relative_to(root) or out.is_relative_to(data):
        raise ValueError('Choose a NEW --out directory outside the handoff and original dataset')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff-root', type=Path,
                        default=Path(__file__).resolve().parents[2])
    parser.add_argument('--mode', choices=['verify', 'audit', 'smoke', 'full'], default='verify')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    root = args.handoff_root.resolve()
    manifest = verify_handoff(root)
    if args.mode == 'verify':
        return
    if not args.data or not args.out:
        parser.error('--data and --out are required for audit/smoke/full')
    data, out = args.data.resolve(), args.out.resolve()
    check_destination(out, root, data)
    repo = root/'repo'
    bundle = root/'assets/image_visual_handoff'
    encoder = root/'assets/distilbert'
    if not (data/'validation/metadata.csv').is_file():
        raise ValueError('Dataset must contain validation/metadata.csv')
    if sha256(data/'validation/metadata.csv') != manifest['dataset_validation_metadata_sha256']:
        raise ValueError('Different validation metadata: do not edit or resplit the shared dataset')
    env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1'}
    out.mkdir(parents=True, exist_ok=False)

    def call(script, *arguments):
        command = [sys.executable, '-X', 'utf8', str(repo/'scripts'/script), *map(str, arguments)]
        print('RUN', ' '.join(command), flush=True)
        subprocess.run(command, cwd=repo, env=env, check=True)

    original_fusion = repo/'outputs/multimodal_visual/visual_v1_20261104/validation'
    visual = out/'visual/validation'
    image = out/'image_mlp/validation'
    text = out/'text/validation'
    common = ['--bundle', bundle, '--data', data]
    if args.mode == 'audit':
        for source, destination in [
            (original_fusion, visual),
            (repo/'outputs/multimodal_visual/image_mlp_control_20261104/validation', image),
            (repo/'outputs/multimodal_text/text_v1_20261104/validation', text)]:
            shutil.copytree(source, destination, ignore=shutil.ignore_patterns('analysis', '__pycache__'))
    else:
        call('evaluate_visual_handoff.py', *common, '--out', out/'visual/smoke', '--limit', '8')
        if args.mode == 'full':
            call('evaluate_visual_handoff.py', *common, '--out', visual)
        fusion_input = visual if args.mode == 'full' else original_fusion
        call('evaluate_image_mlp_control.py', *common, '--fusion-run', fusion_input,
             '--out', out/'image_mlp/smoke', '--limit', '8')
        call('evaluate_text_robustness.py', *common, '--fusion-run', fusion_input,
             '--model-dir', encoder, '--out', out/'text/smoke', '--limit', '8')
        if args.mode == 'smoke':
            print(f'SMOKE COMPLETE: {out}; these 8-sample scores are not formal results')
            return
        call('evaluate_image_mlp_control.py', *common, '--fusion-run', visual, '--out', image)
        call('evaluate_text_robustness.py', *common, '--fusion-run', visual,
             '--model-dir', encoder, '--out', text)
    call('summarize_visual_validation.py', '--run-dir', visual, *common)
    call('analyze_image_mlp_control.py', '--control', image, '--fusion', visual, *common)
    call('analyze_text_robustness.py', '--run', text, *common,
         '--image-control', image, '--fusion-reference', visual)
    verify_handoff(root)
    print(f'{args.mode.upper()} COMPLETE: {out}; no training or Test scoring', flush=True)


if __name__ == '__main__':
    main()
