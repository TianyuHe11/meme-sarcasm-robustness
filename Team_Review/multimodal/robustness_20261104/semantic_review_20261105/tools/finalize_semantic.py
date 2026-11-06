"""Final build of the PR folder with both records, the semantic evidence ZIP and all count/hash placeholders.

Order: (0) reproduction assemble_pr.py, so its README picks up the updated draft; (1) build the semantic folder;
(2) build the semantic evidence ZIP; (3) fill {{SR_ZIP_BYTES}}/{{SR_ZIP_SHA256}} in the semantic README draft;
(4) rebuild the semantic folder; (5) count both folders and fill {{SR_FILES}} {{SR_MANIFEST}} {{TOTAL_FILES}} {{TOTAL_MB}}
{{SR_ZIP_BYTES}} {{SR_ZIP_SHA256}} in the root drafts; (6) assemble_pr.py again (copies the filled root docs, re-verifies the
reproduction manifest). The semantic manifest is verified by the builder. Refuses to run when no placeholder is left.
Usage: python -I -X utf8 finalize_semantic.py --work <repro_20261105> --pr-root <PR folder> --zip <semantic evidence zip>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SEM_REL = 'Team_Review/multimodal/robustness_20261104/semantic_review_20261105'
REP_REL = 'Team_Review/multimodal/robustness_20261104/independent_reproduction_20261105'
ROOT_DRAFTS = ['PR_DESCRIPTION.md', '00_提交PR说明.md']


def run(*args):
    subprocess.run([sys.executable, '-I', '-X', 'utf8', *map(str, args)], check=True)


def fill(path: Path, values: dict, require_done: bool):
    text = path.read_text(encoding='utf-8')
    for key, value in values.items():
        text = text.replace(key, value)
    if require_done and '{{' in text:
        raise ValueError(f'unfilled placeholder in {path}')
    path.write_text(text, encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--pr-root', type=Path, required=True)
    parser.add_argument('--zip', type=Path, required=True)
    args = parser.parse_args()
    work, pr_root, zip_path = args.work.resolve(), args.pr_root.resolve(), args.zip.resolve()
    sem_draft = work / 'semantic_review/draft/README_semantic_review.md'
    drafts = [sem_draft] + [work / 'draft' / n for n in ROOT_DRAFTS]
    for path in drafts:
        if '{{' not in path.read_text(encoding='utf-8'):
            raise ValueError(f'{path.name} has no placeholders left; refusing to run twice')
    if zip_path.exists() or zip_path.with_name(zip_path.name + '.sha256').exists():
        raise FileExistsError(zip_path)
    tools = work / 'semantic_review/tools'
    run(work / 'tools/assemble_pr.py', '--work', work, '--pr-root', pr_root)
    run(tools / 'build_semantic_review_folder.py', '--work', work, '--dest', pr_root / SEM_REL, '--rebuild')
    run(tools / 'make_semantic_evidence_zip.py', '--work', work, '--zip', zip_path)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    zip_values = {'{{SR_ZIP_BYTES}}': f'{zip_path.stat().st_size:,}', '{{SR_ZIP_SHA256}}': digest}
    fill(sem_draft, zip_values, require_done=True)
    run(tools / 'build_semantic_review_folder.py', '--work', work, '--dest', pr_root / SEM_REL, '--rebuild')
    sem, rep = pr_root / SEM_REL, pr_root / REP_REL
    sem_files = [p for p in sem.rglob('*') if p.is_file()]
    rep_files = [p for p in rep.rglob('*') if p.is_file()]
    manifest = json.loads((sem / 'results_manifest.json').read_text(encoding='utf-8'))
    values = dict(zip_values)
    values.update({'{{SR_FILES}}': str(len(sem_files)), '{{SR_MANIFEST}}': str(len(manifest['files'])),
                   '{{TOTAL_FILES}}': str(len(sem_files) + len(rep_files)),
                   '{{TOTAL_MB}}': f"{sum(p.stat().st_size for p in sem_files + rep_files) / 1e6:.2f}"})
    for name in ROOT_DRAFTS:
        fill(work / 'draft' / name, values, require_done=True)
    run(work / 'tools/assemble_pr.py', '--work', work, '--pr-root', pr_root)
    print(json.dumps(values, indent=2, ensure_ascii=False))
    print(f'reproduction files={len(rep_files)} semantic files={len(sem_files)}')


if __name__ == '__main__':
    main()
