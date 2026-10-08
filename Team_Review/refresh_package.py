"""Refresh the team's review snapshot from the existing project files.

Run from this workspace with any Python 3 interpreter. Existing source files
stay in place. Package copies edited after the previous refresh are protected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

PACKAGE = Path(__file__).resolve().parent
WORKSPACE = PACKAGE.parent
PROJECT = WORKSPACE / 'meme-sarcasm-robustness'
ORIGINAL_RUN = '20261001_clip_vitb32_seed42'
LOCAL_RUN = '20261001_clip_vitb32_seed42_zhihan_rtx3080'
REPRO = PROJECT / 'outputs/reproduction/20261001_zhihan_rtx3080'
READABLE = PROJECT / 'outputs/review/20261006_manual_review_readable'
TUTORIAL = PROJECT / f'outputs/image/{LOCAL_RUN}/error_analysis/tutorial'


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build_selection() -> list[tuple[str, Path, Path]]:
    entries: list[tuple[str, Path, Path]] = []

    def add(group: str, source: Path, target: str) -> None:
        entries.append((group, source, PACKAGE / target))

    reviews = [
        (READABLE / 'Manual_Review_English.xlsx', 'Manual_Review_English.xlsx'),
        (READABLE / 'Manual_Review_English.csv', 'Manual_Review_English.csv'),
        (READABLE / '人工检查记录_易读版.xlsx', 'Manual_Review_Chinese.xlsx'),
        (TUTORIAL / '人工检查记录_已补全.csv', 'Manual_Review_Chinese.csv'),
    ]
    for source, name in reviews:
        add('manual_review', source, f'manual_review/{name}')
    for path in sorted(TUTORIAL.glob('*.png')):
        add('review_images', path, f'manual_review/images/{path.name}')
    add('review_images', TUTORIAL / 'processor_evidence.json', 'manual_review/images/processor_evidence.json')

    for run_id, name in [(ORIGINAL_RUN, 'original'), (LOCAL_RUN, 'zhihan_reproduction')]:
        run = PROJECT / 'outputs/image' / run_id
        for filename in ['README.md', 'config.json', 'metrics_validation.json', 'predictions_validation.csv', 'confusion_matrix_validation.png', 'training_log.csv']:
            add(f'baseline_{name}', run / filename, f'image_baseline/{name}/{filename}')
        for filename in ['summary.md', 'examples.csv']:
            add(f'baseline_{name}', run / 'error_analysis' / filename, f'image_baseline/{name}/error_analysis/{filename}')
        if name == 'zhihan_reproduction':
            for path in sorted((run / 'error_analysis').glob('*.png')):
                add(f'baseline_{name}', path, f'image_baseline/{name}/error_analysis/{path.name}')
        for path in sorted((run / 'reeval').iterdir()):
            if path.is_file():
                add(f'baseline_{name}', path, f'image_baseline/{name}/reeval/{path.name}')
        add(f'baseline_{name}', PROJECT / 'checkpoints/image' / run_id / 'best.pt', f'image_baseline/{name}/checkpoints/best.pt')

    documentation = [
        (PROJECT / 'docs/reproduction_zhihan_rtx3080_20261001.md', 'Reproduction_Report_Chinese.md'),
        (PROJECT / 'docs/error_review_walkthrough_中文版.md', 'Error_Review_Guide_Chinese.md'),
        (PROJECT / 'docs/multimodal_interface_confirmation.md', 'Multimodal_Interface_Chinese.md'),
        (PROJECT / 'docs/experiment_log.md', 'Experiment_Log.md'),
        (PROJECT / 'docs/decisions.md', 'Team_Decisions.md'),
        (PROJECT / 'src/image/README.md', 'Image_Baseline_Guide.md'),
    ]
    for source, name in documentation:
        add('documentation', source, f'documentation/{name}')
    for filename in ['requirements.txt', 'requirements-lock.txt', 'configs/image_baseline.json']:
        add('configuration', PROJECT / filename, f'configuration/{filename}')
    feature_meta = PROJECT / 'features/clip_vitb32_pooler_zhihan_rtx3080/meta.json'
    add('configuration', feature_meta, 'configuration/image_feature_metadata.json')

    for source in sorted(REPRO.rglob('*')):
        if source.is_file():
            add('reproduction_evidence', source, f'reproduction_evidence/{source.relative_to(REPRO).as_posix()}')

    program = PROJECT / 'outputs/review/20261001_program_recheck'
    add('program_review', program / 'report_中文版.md', 'program_review/Program_Review_Chinese.md')
    add('program_review', program / 'checks.json', 'program_review/checks.json')
    for source in sorted(program.glob('*.log')):
        add('program_review', source, f'program_review/{source.name}')
    phase_audit = PROJECT / 'outputs/review/20261006_phase1_audit'
    if phase_audit.is_dir():
        for source in sorted(phase_audit.rglob('*')):
            if source.is_file():
                add('phase_audit', source, f'phase_audit/{source.relative_to(phase_audit).as_posix()}')
    fixes = PROJECT / 'outputs/review/20261006_code_fixes'
    if (fixes / 'Code_Fixes_Verification.md').is_file():
        for filename in ['Code_Fixes_Verification.md', 'checks.json', 'negative_integration.json', 'protected_after.json']:
            add('code_fixes', fixes / filename, f'code_fixes/{filename}')
        for source in sorted((fixes / 'logs').glob('*')):
            if source.is_file():
                add('code_fixes', source, f'code_fixes/logs/{source.name}')
        for source in sorted((PROJECT / 'outputs/reproduction/20261006_code_fixes_validation_v2/logs').glob('*')):
            if source.is_file():
                add('code_fixes', source, f'code_fixes/full_reproduction_logs/{source.name}')
        for filename in ['src/image/cache.py', 'src/image/safety.py', 'src/image/train.py',
                         'src/image/evaluate.py', 'src/image/extract_features.py', 'src/common/metrics.py',
                         'src/common/reproduction.py', 'scripts/verify_predictions.py',
                         'scripts/verify_reproduction.py', 'scripts/show_environment.py',
                         'scripts/reproduce_image.ps1', 'tests/test_image_pipeline_safety.py']:
            add('code_fixes', PROJECT / filename, f'code_fixes/source/{filename}')
    return entries


def review_checks() -> None:
    with (TUTORIAL / '人工检查记录_已补全.csv').open(encoding='utf-8-sig', newline='') as stream:
        chinese = list(csv.DictReader(stream))
    with (READABLE / 'Manual_Review_English.csv').open(encoding='utf-8-sig', newline='') as stream:
        english = list(csv.DictReader(stream))
    assert len(chinese) == len(english) == 32
    assert all(row['检查人'] == 'Zhihan Zhu' for row in chinese)
    assert all(row['Reviewer'] == 'Zhihan Zhu' for row in english)
    assert [row['样本编号'] for row in chinese] == [row['Sample ID'] for row in english]


def link(label: str, target: str) -> str:
    return f'[{label}]({quote(target, safe="/.")})'


def make_readme(count: int, byte_count: int) -> str:
    original_metrics = json.loads((PROJECT / f'outputs/image/{ORIGINAL_RUN}/metrics_validation.json').read_text(encoding='utf-8'))
    local_metrics = json.loads((PROJECT / f'outputs/image/{LOCAL_RUN}/metrics_validation.json').read_text(encoding='utf-8'))
    shared_metrics = json.loads((REPRO / 'checkpoint_validation/metrics_validation.json').read_text(encoding='utf-8'))
    return f'''# Team Review — Image Baseline and Manual Review

组员查看入口：先打开中英文检查表，再对照 `manual_review/images/` 中的绿框图集。
此文件夹是现有结果的集中副本；原目录、文件名和实验结构保留。已有项目说明和实验报告继续沿用。

Snapshot date: 2026-10-06 (America/Los_Angeles). This package contains {count} copied files ({byte_count / 1048576:.1f} MiB), plus this index, the source manifest, the workspace inventory, and the refresh script.

## Start here

| What to review | Open | Notes |
|---|---|---|
| Verified code fixes, October 6 | {link('Fix and verification report', 'code_fixes/Code_Fixes_Verification.md')} / {link('Check results', 'code_fixes/checks.json')} | All four reported bugs fixed; regression and complete reproduction evidence. Earlier issue reports remain historical. |
| Phase 1 readiness audit before the code fixes | {link('Readiness report, Chinese', 'phase_audit/Phase1_Readiness_Audit.md')} / {link('Current check results', 'phase_audit/checks.json')} | Covers the October 14 requirements, remaining tasks, code issues, and verification limits. |
| Completed manual review, English | {link('Excel', 'manual_review/Manual_Review_English.xlsx')} / {link('CSV', 'manual_review/Manual_Review_English.csv')} | 32 samples; reviewer: Zhihan Zhu; Excel includes filters, wrapping, and highlighted ambiguous judgments. |
| Completed manual review, Chinese | {link('Excel', 'manual_review/Manual_Review_Chinese.xlsx')} / {link('CSV', 'manual_review/Manual_Review_Chinese.csv')} | The same reviewed samples and original Chinese comments. |
| Images used for the review | {link('False positives', 'manual_review/images/false_positive_review.png')}, {link('False negatives', 'manual_review/images/false_negative_review.png')}, {link('True positives', 'manual_review/images/true_positive_review.png')}, {link('True negatives', 'manual_review/images/true_negative_review.png')} | Green boxes approximate the center crop. Sample IDs match the review tables. |
| Local experiment results | {link('Run README', 'image_baseline/zhihan_reproduction/README.md')} / {link('Confusion matrix', 'image_baseline/zhihan_reproduction/confusion_matrix_validation.png')} | RTX 3080 independent training; full Validation split. |
| Reproduction findings | {link('Existing reproduction report, Chinese', 'documentation/Reproduction_Report_Chinese.md')} / {link('Comparison data', 'reproduction_evidence/comparison.json')} | Original run, shared-checkpoint reevaluation, and independent training are distinguished. |
| Code issues found during review | {link('Existing program review, Chinese', 'program_review/Program_Review_Chinese.md')} | Diagnostic logs and checks.json are in the same folder. |
| Image-to-multimodal interface | {link('Existing interface note, Chinese', 'documentation/Multimodal_Interface_Chinese.md')} | Image features are 768-dimensional pooler_output; team confirmation is still pending in the source note. |

## Results at a glance

| Validation experiment | Macro-F1 | Accuracy | Results |
|---|---:|---:|---|
| Original image baseline (Yuxiang) | {original_metrics['macro_f1']:.6f} | {original_metrics['accuracy']:.6f} | {link('Original run', 'image_baseline/original/README.md')} |
| Shared checkpoint reevaluated on Zhihan's machine | {shared_metrics['macro_f1']:.6f} | {shared_metrics['accuracy']:.6f} | {link('Metrics', 'reproduction_evidence/checkpoint_validation/metrics_validation.json')} |
| Zhihan's independent training | {local_metrics['macro_f1']:.6f} | {local_metrics['accuracy']:.6f} | {link('Metrics', 'image_baseline/zhihan_reproduction/metrics_validation.json')} |

These are image-only CLIP ViT-B/32 results, seed 42, threshold 0.5, evaluated on 699 Validation samples. Test has not been scored. Labels use 0 = non-sarcastic and 1 = sarcastic.

The manual review contains eight examples from each prediction category. It is a selected set, not a random sample of all errors. Human judgments are recorded separately from dataset labels. Crop-related explanations are hypotheses to validate; the green boxes alone do not establish a cause of error.

## Folder guide

| Folder | Contents |
|---|---|
| `manual_review/` | Final Chinese and English XLSX/CSV tables and the green-box review images. Older incomplete templates are left in their original locations. |
| `image_baseline/original/` | Original run configuration, metrics, 699-row predictions, training log, error summary, checkpoint reevaluation, and the small classifier-head checkpoint. |
| `image_baseline/zhihan_reproduction/` | Independent local run, the same core outputs, four error-analysis image grids, and its classifier-head checkpoint. |
| `reproduction_evidence/` | Existing comparison, environment, original file hashes, changed predictions, checkpoint reevaluation, and per-step logs. |
| `documentation/` | Existing reproduction report, manual-review guide, interface note, experiment log, decisions, and image-group guide. Chinese documents retain their original language. |
| `configuration/` | Existing baseline config, dependency files, and feature-cache metadata. |
| `program_review/` | Existing issue report and diagnostic evidence. Smoke-test and deliberately altered experiment outputs remain in their original review folder. |
| `phase_audit/` | October 6 readiness review before the fixes, data/dependency/prediction checks, and isolated checkpoint replay outputs. |
| `code_fixes/` | Current fix report, regression and reproduction logs, verification receipts, and the changed source files. |

Copied reports and run READMEs retain their original wording. Run commands and paths in those documents refer to the original project layout, not the renamed snapshot folders. The included best.pt files contain classifier heads; pretrained CLIP weights remain in the original cache.

## Reuse the existing project locations

The following links work when `Team_Review` remains beside the original project folder. They are local references rather than package copies.

| Existing location | Purpose |
|---|---|
| {link('Project master README, Chinese', '../CSCI566_Meme_Sarcasm_Project_README_中文版.md')} | Existing project rules and milestone requirements. |
| {link('All 261 misclassified original images', '../人工筛查_本机复现/说明.txt')} | Reuses the existing 102 false-positive and 159 false-negative image copies. |
| {link('Original dataset folders', '../validation/metadata.csv')} | Validation metadata and image paths; Train and Test stay beside it. |
| {link('Image source code', '../meme-sarcasm-robustness/src/image/README.md')} | Existing training, evaluation, and feature-extraction entry point. |
| {link('All original outputs', '../meme-sarcasm-robustness/outputs/')} | Full archive including diagnostic fixtures and the earlier review templates. |
| {link('Feature cache metadata', '../meme-sarcasm-robustness/features/clip_vitb32_pooler_zhihan_rtx3080/meta.json')} | Locates the Train/Validation feature tensors for later use. |
| {link('Original project proposal', '../Meme_Sarcasm_Robustness_Project_Proposal_10Week_Final (1).docx')} | Existing proposal document. |

Dataset images, the full set of misclassified images, feature tensors, Hugging Face weights, the virtual environment, pip cache, original ZIP, editor lock files, and authoring previews are kept at their existing locations. Current text and multimodal folders contain placeholders rather than completed baseline outputs.

## Sources and refresh

- {link('File manifest', 'manifest.csv')} maps every copied file to its workspace-relative source, with byte size, modification time, and SHA-256.
- {link('Workspace inventory', 'workspace_inventory.json')} summarizes the reviewed top-level folders and their role.
- {link('Refresh script', 'refresh_package.py')} recreates the selected copies from the existing sources. From the workspace root, run `python Team_Review/refresh_package.py` after saving changes in the original files. For a partial refresh, append `--groups documentation code_fixes`; other copies and manifest entries are preserved.

Treat this folder as a dated review snapshot. Edit the original review tables and reports, then refresh; the script stops if a previously copied file was edited inside this package. The core review files are self-contained, while the local-reference section needs the original workspace. No files have been sent or uploaded to other people.
'''


def folder_stats(path: Path) -> dict:
    count = 0
    total = 0
    for item in path.rglob('*'):
        if item.is_file() and not item.is_symlink():
            count += 1
            total += item.stat().st_size
    return {'files': count, 'bytes': total, 'size_mib': round(total / 1048576, 2)}


def inventory() -> dict:
    roles = {
        '.pip-cache': 'Existing installation cache; retained in place.',
        '.review_csv_work': 'Authoring scripts, previews, and backups from the spreadsheet work; retained in place.',
        '人工筛查_本机复现': 'Existing complete collection of 261 misclassified original images; linked from the index.',
        'train': 'Fixed Train dataset; retained in place.',
        'validation': 'Fixed Validation dataset; retained in place.',
        'test': 'Fixed Test dataset; retained in place, with no Test evaluation outputs.',
        'meme-sarcasm-robustness': 'Source code, config, docs, checkpoints, caches, experiments, and review outputs.',
    }
    top = []
    for path in sorted(WORKSPACE.iterdir()):
        if path.name == PACKAGE.name:
            continue
        item = {'path': path.name, 'kind': 'directory' if path.is_dir() else 'file'}
        if path.is_dir():
            item.update(folder_stats(path))
            item['role'] = roles.get(path.name, 'Existing workspace folder; retained in place.')
        else:
            item['bytes'] = path.stat().st_size
            item['role'] = 'Existing project document or source archive; retained in place.'
        top.append(item)
    components = []
    for path in sorted(PROJECT.iterdir()):
        item = {'path': path.relative_to(WORKSPACE).as_posix(), 'kind': 'directory' if path.is_dir() else 'file'}
        item.update(folder_stats(path) if path.is_dir() else {'bytes': path.stat().st_size})
        components.append(item)
    return {'snapshot_date': '2026-10-06', 'timezone': 'America/Los_Angeles', 'workspace': '.', 'top_level': top, 'project_components': components}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', help='Refresh only these groups; preserve the other package copies.')
    args = parser.parse_args()
    selection = build_selection()
    if args.groups:
        known = {group for group, _, _ in selection}
        if set(args.groups) - known:
            parser.error(f'Unknown groups: {set(args.groups) - known}')
        selection = [entry for entry in selection if entry[0] in args.groups]
    if not args.groups or 'manual_review' in args.groups:
        review_checks()
    old_manifest = PACKAGE / 'manifest.csv'
    previous = {}
    previous_records = []
    if old_manifest.exists():
        with old_manifest.open(encoding='utf-8-sig', newline='') as stream:
            previous_records = list(csv.DictReader(stream))
            previous = {row['package_path']: row['sha256'] for row in previous_records}
    destinations = set()
    for _, source, target in selection:
        assert source.is_file(), f'Missing source: {source}'
        assert source.resolve().is_relative_to(WORKSPACE.resolve())
        assert target.resolve().is_relative_to(PACKAGE.resolve())
        relative = target.relative_to(PACKAGE).as_posix()
        assert relative not in destinations, f'Duplicate destination: {relative}'
        destinations.add(relative)
        if target.exists():
            allowed = previous.get(relative)
            if allowed is None or digest(target) != allowed:
                raise RuntimeError(f'Package file has local edits: {relative}. Preserve those edits before refreshing.')

    # Update only the navigation entry in the already-existing master README.
    master = WORKSPACE / 'CSCI566_Meme_Sarcasm_Project_README_中文版.md'
    master_bytes = master.read_bytes()
    master_text = master_bytes.decode('utf-8-sig')
    if 'Team_Review/README.md' not in master_text:
        newline = '\r\n' if '\r\n' in master_text else '\n'
        first_end = master_text.find(newline)
        entry = newline.join(['', '> **组员查看入口：** [Team_Review — 实验输出与中英文人工检查表](Team_Review/README.md)。包含原始实验、本机复现、错误分析和程序检查报告；原有文件结构保留。', ''])
        backup = WORKSPACE / '.review_csv_work/Project_Master_README_before_team_index.md'
        if not backup.exists():
            backup.write_bytes(master_bytes)
        updated = master_text[:first_end + len(newline)] + entry + master_text[first_end + len(newline):]
        master.write_bytes((('\ufeff' if master_bytes.startswith(b'\xef\xbb\xbf') else '') + updated).encode('utf-8'))

    records = []
    for group, source, target in selection:
        source_hash = digest(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        assert digest(target) == source_hash
        assert digest(source) == source_hash
        records.append({
            'group': group,
            'package_path': target.relative_to(PACKAGE).as_posix(),
            'source_path': source.relative_to(WORKSPACE).as_posix(),
            'size_bytes': source.stat().st_size,
            'source_modified_utc': datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat(),
            'sha256': source_hash,
        })
    if args.groups:
        records.extend(row for row in previous_records if row['group'] not in args.groups)
    records.sort(key=lambda row: row['package_path'])
    for row in records:
        row['size_bytes'] = int(row['size_bytes'])
        assert digest(PACKAGE / row['package_path']) == row['sha256'], row['package_path']
    with old_manifest.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (PACKAGE / 'README.md').write_text(make_readme(len(records), sum(row['size_bytes'] for row in records)), encoding='utf-8')
    (PACKAGE / 'workspace_inventory.json').write_text(json.dumps(inventory(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'package': str(PACKAGE), 'index': str(PACKAGE / 'README.md'), 'copied_files': len(records), 'size_mib': round(sum(row['size_bytes'] for row in records) / 1048576, 2), 'all_copies_hash_verified': True, 'existing_master_index_updated': True, 'original_files_moved': 0}, ensure_ascii=True))


if __name__ == '__main__':
    main()
