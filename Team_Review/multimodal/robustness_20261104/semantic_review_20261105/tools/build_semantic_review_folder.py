"""Build the Git-friendly semantic-review record folder (byte-identical copies + SHA256 manifest), then verify it.

Copies the final review tables, the two core-case contact sheets, summaries, the fixed protocol (analysis plan and the
exact workflow scripts), tools and logs. Raw agent outputs, the 181 rendered views and the private review set stay in the
local evidence archive. README.md (reviewer fills in the name) is excluded from the manifest like in the reproduction record.
Usage: python -I -X utf8 build_semantic_review_folder.py --work <repro_20261105> --dest <.../semantic_review_20261105> [--rebuild]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

FOLDER_NAME = 'semantic_review_20261105'
EXCLUDED = ['README.md']


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args()
    work, dest = args.work.resolve(), args.dest.resolve()
    if dest.name != FOLDER_NAME:
        raise ValueError(f'destination must be named {FOLDER_NAME}')
    if dest.exists():
        if not args.rebuild:
            raise FileExistsError(dest)
        shutil.rmtree(dest)
    sr = work / 'semantic_review'
    plan = {
        'README.md': sr / 'draft/README_semantic_review.md',
        '语义复核样本表.csv': sr / 'analysis/final/语义复核样本表.csv',
        'semantic_review_samples.csv': sr / 'analysis/final/semantic_review_samples.csv',
        'core_cases_13.csv': sr / 'analysis/final/core_cases_13.csv',
        'figures/core_cases_visual_8.jpg': sr / 'figures/core_cases_visual_8.jpg',
        'figures/core_cases_text_5.jpg': sr / 'figures/core_cases_text_5.jpg',
        'analysis/selection_summary.json': sr / 'manifest/selection_summary.json',
        'analysis/population_stats.json': sr / 'analysis/population_stats.json',
        'analysis/blind_agreement_summary.json': sr / 'reviews/blind_summary.json',
        'analysis/stratum_summary.json': sr / 'analysis/final/stratum_summary.json',
        'analysis/near_duplicate_captions.json': sr / 'analysis/near_duplicate_captions.json',
        'protocol/analysis_plan.md': sr / 'protocol/analysis_plan.md',
        'protocol/blind_review_workflow_rubric_v2.js': sr / 'protocol/blind_review_workflow_rubric_v2.js',
        'protocol/blind_review_workflow_rubric_v1_pilot.js': sr / 'protocol/blind_review_workflow_rubric_v1_pilot.js',
        'protocol/adjudication_workflow.js': sr / 'protocol/adjudication_workflow.js',
        'tools/verify_results_manifest.py': work / 'tools/verify_results_manifest.py',
    }
    for path in sorted((sr / 'tools').glob('*.py')):
        plan[f'tools/{path.name}'] = path
    for path in sorted((sr / 'logs').glob('*.log')):
        plan[f'run_logs/{path.stem}_log.txt'] = path
    provenance = {}
    for rel, src in plan.items():
        if not src.is_file():
            raise FileNotFoundError(src)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        if sha256(src) != sha256(target):
            raise RuntimeError(f'copy mismatch {src}')
        provenance[rel] = {'source': src.relative_to(work).as_posix(), 'source_sha256': sha256(src),
                           'transformation': 'byte-identical copy'}
    (dest / '.gitattributes').write_text(
        '# Keep review evidence byte-identical on every platform (SHA256 values in results_manifest.json).\n* -text\n',
        encoding='utf-8', newline='\n')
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
         'description': 'SHA256 of every file in this folder except the excluded human-edited record; copies are byte-identical to the local semantic-review work files named in source (paths relative to the local work root repro_20261105/)',
         'excluded': EXCLUDED, 'files': files}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    total = sum(1 for p in dest.rglob('*') if p.is_file())
    size = sum(p.stat().st_size for p in dest.rglob('*') if p.is_file())
    print(f'files={total} manifest_entries={len(files)} bytes={size}')
    subprocess.run([sys.executable, '-I', '-X', 'utf8', str(dest / 'tools/verify_results_manifest.py'), str(dest)], check=True)


if __name__ == '__main__':
    main()
