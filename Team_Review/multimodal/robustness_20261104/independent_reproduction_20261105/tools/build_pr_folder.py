"""Assemble the curated, Git-friendly reproduction folder (byte-identical copies + SHA256 manifest).

Copies only small result tables, manifests, logs, environment records, comparison tables and tools.
Per the handoff README, full per-sample predictions, feature caches (.pt), models and ZIPs are NOT copied.
Run: python -I -X utf8 build_pr_folder.py --work <repro_20261105> --dest <.../independent_reproduction_20261105>
The destination must not exist; hand-written Markdown is added afterwards and the manifest re-generated with --manifest-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

RESULTS = {
    'visual/validation': ['aggregate.csv', 'metrics.csv', 'clean_reference_comparison.csv', 'image_multimodal_comparison.csv',
                          'image_multimodal_comparison_summary.csv', 'replacement_diagnostics.csv', 'replacement_summary.json',
                          'manifest.json', 'asset_verification.json', 'analysis/audit.json', 'analysis/verified_comparison.csv',
                          'analysis/historical_clean_prediction_drift.csv'],
    'image_mlp/validation': ['aggregate.csv', 'metrics.csv', 'clean_reference_comparison.csv', 'manifest.json'],
    'image_mlp/analysis': ['audit.json', 'comparison.csv', 'comparison_by_seed.csv', 'paired_correctness_by_class.csv'],
    'text/validation': ['aggregate.csv', 'metrics.csv', 'clean_reference_comparison.csv', 'effective_text_changes.csv', 'manifest.json'],
    'text/analysis': ['audit.json', 'verified_comparison.csv', 'clean_prediction_drift.csv'],
}
COMPARISON = ['comparison_summary.json', '01_file_level_sha256_comparison.csv', '02_prediction_groups_comparison.csv',
              '03_per_sample_label_disagreements.csv', '04_replacement_diagnostic_comparison.csv',
              '05_metrics_by_model_condition_seed.csv', '06_metric_integrity_issues.csv', '07_aggregate_mean_sd_comparison.csv',
              '08_table_comparison_summary.csv', '09_table_cell_differences.csv', '10_text_derived_strings_and_features.csv',
              '11_manifest_field_comparison.csv', '12_review_template_table_all_114.csv', '13_near_threshold_predictions.csv']
ENVIRONMENT = ['environment_capture.json', 'pip_freeze.txt', 'pip_check.txt', 'versions_vs_reference.csv',
               'show_environment_output.txt', 'machine.json']
TOOLS = ['compare_with_reference.py', 'compare_dirs.py', 'check_inputs_ids_threshold.py', 'hash_tree.py',
         'capture_environment.py', 'versions_vs_reference.py', 'near_threshold_report.py', 'render_record_tables.py',
         'compare_visual_bundle_zip.py', 'build_pr_folder.py', 'verify_results_manifest.py', 'assemble_pr.py',
         'supplementary_checks.py', 'make_evidence_zip.py', 'finalize_pr.py']


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(src: Path, dst: Path, provenance: dict, dest_root: Path, source_label: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copyfile(src, dst)
    if sha256(src) != sha256(dst):
        raise RuntimeError(f'copy mismatch {src}')
    provenance[dst.relative_to(dest_root).as_posix()] = {'source': source_label, 'source_sha256': sha256(src),
                                                          'transformation': 'byte-identical copy'}


EXCLUDED = ['README.md']  # the human-edited record (reviewer fills in the name) is intentionally not pinned


def write_manifest(dest: Path, provenance: dict):
    files = {}
    for path in sorted(p for p in dest.rglob('*') if p.is_file() and p.name != 'results_manifest.json'):
        rel = path.relative_to(dest).as_posix()
        if rel in EXCLUDED:
            continue
        entry = {'sha256': sha256(path), 'bytes': path.stat().st_size}
        entry.update(provenance.get(rel, {'source': 'written for this record', 'transformation': 'new file'}))
        files[rel] = entry
    (dest / 'results_manifest.json').write_text(json.dumps(
        {'schema_version': 1,
         'description': 'SHA256 of every file in this folder except the excluded human-edited record; curated copies are byte-identical to the local reproduction outputs named in source (paths relative to the local work root repro_20261105/)',
         'excluded': EXCLUDED, 'files': files}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--manifest-only', action='store_true')
    args = parser.parse_args()
    work, dest = args.work.resolve(), args.dest.resolve()
    prov_path = work / 'draft/provenance.json'
    if args.manifest_only:
        provenance = json.loads(prov_path.read_text(encoding='utf-8'))
        print('files in manifest:', write_manifest(dest, provenance))
        return
    if dest.exists():
        raise FileExistsError(f'{dest} exists; remove it first')
    provenance = {}
    full = work / 'outputs/full_20261105'
    for folder, names in RESULTS.items():
        for name in names:
            copy(full / folder / name, dest / 'results' / folder / name, provenance, dest,
                 f'outputs/full_20261105/{folder}/{name}')
    checks = work / 'checks'
    for name in COMPARISON:
        copy(checks / 'full_vs_reference' / name, dest / 'comparison/full_vs_reference' / name, provenance, dest,
             f'checks/full_vs_reference/{name}')
    copy(checks / 'inputs_ids_threshold_check.json', dest / 'comparison/inputs_ids_threshold_check.json', provenance, dest,
         'checks/inputs_ids_threshold_check.json')
    copy(checks / 'supplementary_checks.json', dest / 'comparison/supplementary_checks.json', provenance, dest,
         'checks/supplementary_checks.json')
    for sub in ('audit_vs_reference', 'smoke_vs_reference'):
        for path in sorted((checks / sub).glob('*.csv')):
            copy(path, dest / 'comparison' / sub / path.name, provenance, dest, f'checks/{sub}/{path.name}')
    before = (checks / 'dataset_tree_sha256_BEFORE.tsv').read_bytes()
    after = (checks / 'dataset_tree_sha256_AFTER.tsv').read_bytes()
    summary = {'dataset_root': 'E:/Project/USC_master/Courses/cs566/big_proj/data/MMSoc_Memotion_exported (extracted from MMSoc_Memotion_exported.zip)',
               'files': before.decode('utf-8').count('\n') - 1,
               'tree_digest_before': hashlib.sha256(before).hexdigest(), 'tree_digest_after': hashlib.sha256(after).hexdigest(),
               'identical_before_after': before == after,
               'note': 'tree digest = SHA256 of the TSV manifest (relative_path, size, sha256 of every file); full TSVs kept in the local evidence archive'}
    (dest / 'comparison').mkdir(parents=True, exist_ok=True)
    (dest / 'comparison/dataset_unchanged_before_after.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
                                                                         encoding='utf-8', newline='\n')
    for path in sorted((work / 'logs').glob('*.log')):
        copy(path, dest / 'run_logs' / (path.stem + '_log.txt'), provenance, dest, f'logs/{path.name}')
    for name in ENVIRONMENT:
        copy(work / 'environment' / name, dest / 'environment' / name, provenance, dest, f'environment/{name}')
    for name in TOOLS:
        copy(work / 'tools' / name, dest / 'tools' / name, provenance, dest, f'tools/{name}')
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('copied files:', len(provenance))


if __name__ == '__main__':
    main()
