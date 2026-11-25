"""Maintainer-only capture of immutable source evidence; normal runs use the saved snapshot."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from .common import ROOT, REVIEW, SEEDS, save_json, sha, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--handoff', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    args = p.parse_args()
    dest = REVIEW / 'inputs'
    dest.mkdir(parents=True, exist_ok=False)
    records = {}
    def git_bytes(ref, source, target):
        commit = subprocess.check_output(['git', 'rev-parse', ref], cwd=ROOT).decode().strip()
        payload = subprocess.check_output(['git', 'show', f'{commit}:{source}'], cwd=ROOT)
        out = dest / target
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
        records[target] = dict(source='git', commit=commit, path=source, sha256=sha(out))
    files = {
        'robustness/corrupted_validation_text.csv': 'canonical.csv',
        'robustness/perturbation_protocol.json': 'text_protocol.json',
        'robustness/frozen_seed42_error_analysis.csv': 'text_frozen_noise.csv',
        'robustness/finetuned_reference_error_analysis.csv': 'text_finetuned_noise.csv',
        'predictions_validation.csv': 'text_finetuned_clean.csv',
        'frozen_baseline_three_seed_summary.csv': 'text_frozen_summary.csv',
    }
    for s in SEEDS:
        files[f'frozen_runs/seed{s}_predictions.csv'] = f'text_frozen_clean_seed{s}.csv'
    for source, target in files.items():
        git_bytes('origin/text-model-week-2', f'Team_Review/text/{source}', target)
    for s in SEEDS:
        git_bytes('origin/main', f'Team_Review/image/robustness_20261103/run/predictions/clean/seed{s}.csv', f'image_linear_clean_seed{s}.csv')
    checksums = {}
    for line in (args.handoff / 'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        digest, rel = line.split('  ', 1)
        checksums[rel.replace('\\', '/')] = digest
    assets = {}
    def frozen(source, target=None):
        path = args.handoff / source
        verify(path, checksums[source])
        assets[source] = checksums[source]
        if target:
            out = dest / target
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
            records[target] = dict(source='frozen_handoff_20261104', path=source, sha256=sha(out))
    for path in sorted((args.handoff / 'assets/distilbert').iterdir()):
        if path.is_file():
            frozen(path.relative_to(args.handoff).as_posix())
    for source in ['assets/image_visual_handoff/features/clean.pt',
                   'assets/image_visual_handoff/sample_manifest.csv',
                   'assets/image_visual_handoff/bundle_manifest.json',
                   'repo/data/processed/features/distilbert_first_token/validation.pt',
                   'repo/docs/checkpoints_manifest.csv']:
        frozen(source)
    import pandas as pd
    manifest = pd.read_csv(args.handoff / 'repo/docs/checkpoints_manifest.csv')
    selected = manifest[(manifest.model_name.isin(['distilbert_clip_frozen', 'distilbert_frozen_mlp_text_only'])) & ~manifest.run_id.str.contains('reproduction|rerun')]
    if len(selected) != 6:
        raise ValueError('Expected six reference heads')
    for source in selected.path:
        frozen('repo/' + source)
    visual = ['clean', 'blur_sigma1', 'blur_sigma2', 'blur_sigma4', 'occlusion_10', 'occlusion_25', 'occlusion_40', 'gray']
    for s in SEEDS:
        frozen(f'repo/outputs/multimodal_text/text_v1_20261104/validation/predictions/text_mlp/clean/seed{s}.csv', f'text_mlp_clean_seed{s}.csv')
        for c in visual:
            frozen(f'repo/outputs/multimodal_visual/visual_v1_20261104/validation/predictions_shared/{c}/seed{s}.csv', f'visual/fusion/{c}/seed{s}.csv')
            frozen(f'repo/outputs/multimodal_visual/image_mlp_control_20261104/validation/predictions/{c}/seed{s}.csv', f'visual/image_mlp/{c}/seed{s}.csv')
    save_json(dest / 'sources.json', records)
    save_json(REVIEW / 'asset_contract.json', dict(schema=1, assets=assets,
        validation_metadata_sha256=sha(args.data / 'validation/metadata.csv'),
        source_snapshot_sha256=sha(dest / 'sources.json'), training_performed=False, test_scored=False))
    print(f'Captured {len(records)} evidence files and {len(assets)} pinned local assets.')


if __name__ == '__main__':
    main()
