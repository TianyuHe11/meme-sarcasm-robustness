"""Curate small review artifacts or build the dated, offline validation handoff.

Only explicit source/assets are copied. No dataset root, .git, venv, HF tokens,
untracked source files, or raw image collection is traversed.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT/'Team_Review/multimodal/robustness_20261104'
RUNS = {'visual': 'outputs/multimodal_visual/visual_v1_20261104',
        'image_mlp': 'outputs/multimodal_visual/image_mlp_control_20261104',
        'text': 'outputs/multimodal_text/text_v1_20261104'}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_checked(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise ValueError(f'Refusing to replace a different file: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source, destination):
    for path in sorted(source.rglob('*')):
        relative = path.relative_to(source)
        if path.is_file() and '__pycache__' not in relative.parts:
            copy_checked(path, destination/relative)


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': dict(sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()
                                    if d.metadata.get('Name')))}


def prepare_review():
    destination = REVIEW/'results'
    if destination.exists() or (REVIEW/'results_manifest.json').exists():
        raise FileExistsError('Curated results already exist; do not overwrite review evidence')
    selected = {
        'visual': ['validation/aggregate.csv', 'validation/clean_reference_comparison.csv',
                   'validation/analysis/audit.json', 'validation/analysis/visual_macro_f1_comparison.png'],
        'image_mlp': ['validation/aggregate.csv', 'analysis/comparison.csv', 'analysis/comparison_by_seed.csv',
                      'analysis/audit.json', 'analysis/three_model_comparison.png', 'analysis/review_cases.csv'],
        'text': ['validation/aggregate.csv', 'validation/effective_text_changes.csv',
                 'analysis/verified_comparison.csv', 'analysis/audit.json', 'analysis/text_noise_curves.png',
                 'analysis/text_missing_diagnostic.png', 'analysis/review_cases.csv']}
    records = {}
    for group, names in selected.items():
        for relative in names:
            source = ROOT/RUNS[group]/relative
            target = destination/group/relative
            if relative == 'analysis/review_cases.csv' and group == 'image_mlp':
                with source.open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                for row in rows:
                    local = row.pop('image_abspath')
                    filename = local.replace('\\', '/').rsplit('/', 1)[-1]
                    row['dataset_image_path'] = 'validation/images/'+filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('x', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            else:
                copy_checked(source, target)
            records[target.relative_to(REVIEW).as_posix()] = {
                'source': source.relative_to(ROOT).as_posix(), 'source_sha256': sha256(source),
                'curated_sha256': sha256(target),
                'transformation': 'absolute image path replaced by dataset-relative path' if target.name == 'review_cases.csv' and group == 'image_mlp' else 'byte-identical copy'}
    (REVIEW/'results_manifest.json').write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8')
    (REVIEW/'environment_versions.json').write_text(json.dumps(environment(), indent=2)+'\n', encoding='utf-8')
    print(f'Prepared {len(records)} curated review files in {REVIEW}')


def build(args):
    if not args.visual_bundle or not args.model_dir or not args.out_root:
        raise ValueError('build requires --visual-bundle, --model-dir, and --out-root')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise ValueError('Commit the reviewed core files before building an exact source snapshot')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        raise ValueError('Unsafe package name')
    output = args.out_root.resolve()
    package = output/args.name
    archive = output/(args.name+'.zip')
    checksum = output/(args.name+'.zip.sha256')
    if output.is_relative_to(ROOT) or any(p.exists() for p in [package, archive, checksum]):
        raise ValueError('Use a new package outside the Git checkout; no overwrites')
    package.mkdir(parents=True)
    repo = package/'repo'
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    for relative in filter(None, tracked):
        source = (ROOT/relative).resolve()
        parts = Path(relative).parts
        if (not source.is_relative_to(ROOT) or any(p in {'.git', '.venv', '__pycache__', 'hf_cache', '.aws'} for p in parts)
                or Path(relative).name.startswith('.env') and Path(relative).name != '.env.example'):
            raise ValueError(f'Unexpected tracked secret/environment path: {relative}')
        copy_checked(source, repo/relative)
    pins = list(csv.DictReader((ROOT/'docs/checkpoints_manifest.csv').open(encoding='utf-8-sig', newline='')))
    count = 0
    for row in pins:
        if re.fullmatch(r'20261016_(distilbert_clip(?:_frozen)?|clip_frozen_mlp_image_only|distilbert_frozen_mlp_text_only)_seed4[234]', row['run_id']):
            source = ROOT/row['path']
            if sha256(source) != row['sha256']:
                raise ValueError('Checkpoint hash mismatch before packaging')
            copy_checked(source, repo/row['path'])
            count += 1
    if count != 9:
        raise ValueError(f'Expected exactly 9 existing heads; found {count}')
    for name in ['meta.json', 'validation.pt']:
        relative = 'data/processed/features/distilbert_first_token/'+name
        copy_checked(ROOT/relative, repo/relative)
    run_map = json.loads((args.visual_bundle/'multimodal_runs.json').read_text())
    for run_id in run_map.values():
        for name in ['config.json', 'metrics_validation.json', 'predictions_validation.csv', 'training_log.csv']:
            relative = f'outputs/multimodal/{run_id}/{name}'
            copy_checked(ROOT/relative, repo/relative)
    for relative in RUNS.values():
        copy_tree(ROOT/relative, repo/relative)
    copy_tree(args.visual_bundle, package/'assets/image_visual_handoff')
    for name in ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt']:
        copy_checked(args.model_dir/name, package/'assets/distilbert'/name)
    copy_checked(REVIEW/'SUMMARY_中文.md', package/'SUMMARY_中文.md')
    (package/'README.md').write_text(
        '# 多模态鲁棒性交接（2026-11-04）\n\n'
        '先读 [交接说明与完整复现命令](repo/Team_Review/multimodal/robustness_20261104/README.md)，'
        '以及 [可转发中文总结](SUMMARY_中文.md)。\n\n'
        '在本顶层运行 `python repo/scripts/reproduce_multimodal_handoff.py --mode verify`。'
        'audit/smoke/full 还需要自己的共享数据集路径和新的输出目录。\n\n'
        '本包用于复现今天的验证与审计；不包含完整数据集、虚拟环境、Train 特征或后续新模型。'
        '确切源码 commit 与全部文件校验值见 MANIFEST.json；请另行核对 ZIP 外部 .sha256。\n', encoding='utf-8')
    env = package/'environment'
    env.mkdir()
    (env/'versions.json').write_text(json.dumps(environment(), indent=2)+'\n', encoding='utf-8')
    copy_checked(ROOT/'requirements-robustness-reproduction.txt', env/'requirements-robustness-reproduction.txt')
    text = json.loads((ROOT/RUNS['text']/'validation/manifest.json').read_text())
    manifest = {'schema_version': 1, 'prepared_for_date': '2026-11-04',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'package_name': args.name,
        'code_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'upstream_base_revision': '1211a6399aa4f26b60f83766022111bf6120c971',
        'contains_full_dataset': False, 'contains_virtual_environment': False,
        'checkpoints': 9, 'dataset_validation_metadata_sha256': text['dataset_validation_metadata_sha256'],
        'reference_run_manifests_sha256': {key: sha256(ROOT/path/'validation/manifest.json') for key, path in RUNS.items()},
        'visual_bundle_manifest_sha256': sha256(args.visual_bundle/'bundle_manifest.json'),
        'files_sha256': {p.relative_to(package).as_posix(): sha256(p)
                         for p in sorted(package.rglob('*')) if p.is_file()}}
    (package/'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    sums = {**manifest['files_sha256'], 'MANIFEST.json': sha256(package/'MANIFEST.json')}
    (package/'SHA256SUMS.txt').write_text(''.join(f'{digest}  {name}\n' for name, digest in sorted(sums.items())), encoding='utf-8')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
        for path in sorted(package.rglob('*')):
            if path.is_file():
                zipped.write(path, path.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as zipped:
        bad = zipped.testzip()
        if bad:
            raise ValueError(f'ZIP CRC failed: {bad}')
    digest = sha256(archive)
    checksum.write_text(f'{digest}  {archive.name}\n', encoding='utf-8')
    print(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size,
        'sha256': digest, 'files': len(sums)+1, 'code_revision': manifest['code_revision']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare-review', 'build'], default='build')
    parser.add_argument('--visual-bundle', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--out-root', type=Path)
    parser.add_argument('--name', default='multimodal-robustness-handoff-20261104')
    args = parser.parse_args()
    if args.mode == 'prepare-review':
        prepare_review()
    else:
        build(args)


if __name__ == '__main__':
    main()
