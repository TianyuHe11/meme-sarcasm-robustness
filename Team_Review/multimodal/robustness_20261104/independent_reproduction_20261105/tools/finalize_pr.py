"""Final build: rebuild the PR folder, build the evidence ZIP, fill count/hash placeholders, reassemble, verify.

Placeholders in draft/README_draft.md, draft/PR_DESCRIPTION.md and draft/00_提交PR说明.md:
{{RECORD_FILES}} {{MANIFEST_FILES}} {{RECORD_MB}} {{EVIDENCE_ZIP_BYTES}} {{EVIDENCE_ZIP_SHA256}}
Usage: python -I -X utf8 finalize_pr.py --work <repro_20261105> --pr-root <PR folder> --zip <evidence zip path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

RECORD_REL = 'Team_Review/multimodal/robustness_20261104/independent_reproduction_20261105'
DRAFTS = ['README_draft.md', 'PR_DESCRIPTION.md', '00_提交PR说明.md']


def run(*args):
    subprocess.run([sys.executable, '-I', '-X', 'utf8', *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--pr-root', type=Path, required=True)
    parser.add_argument('--zip', type=Path, required=True)
    args = parser.parse_args()
    work, pr_root, zip_path = args.work.resolve(), args.pr_root.resolve(), args.zip.resolve()
    record = pr_root / RECORD_REL
    draft = work / 'draft'
    for name in DRAFTS:
        if '{{' not in (draft / name).read_text(encoding='utf-8'):
            raise ValueError(f'{name} has no placeholders left; refusing to run twice')
    if pr_root.exists():
        shutil.rmtree(pr_root)
    (draft / 'provenance.json').unlink(missing_ok=True)
    run(work / 'tools/build_pr_folder.py', '--work', work, '--dest', record)
    run(work / 'tools/assemble_pr.py', '--work', work, '--pr-root', pr_root)
    manifest = json.loads((record / 'results_manifest.json').read_text(encoding='utf-8'))
    record_files = sum(1 for p in record.rglob('*') if p.is_file())
    record_bytes = sum(p.stat().st_size for p in record.rglob('*') if p.is_file())
    values = {'{{RECORD_FILES}}': str(record_files), '{{MANIFEST_FILES}}': str(len(manifest['files'])),
              '{{RECORD_MB}}': f'{record_bytes / 1e6:.2f}'}
    if zip_path.exists() or zip_path.with_name(zip_path.name + '.sha256').exists():
        raise FileExistsError(zip_path)
    run(work / 'tools/make_evidence_zip.py', '--work', work, '--zip', zip_path)
    values['{{EVIDENCE_ZIP_BYTES}}'] = f'{zip_path.stat().st_size:,}'
    values['{{EVIDENCE_ZIP_SHA256}}'] = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    for name in DRAFTS:
        path = draft / name
        text = path.read_text(encoding='utf-8')
        for key, value in values.items():
            text = text.replace(key, value)
        if '{{' in text:
            raise ValueError(f'unfilled placeholder in {name}')
        path.write_text(text, encoding='utf-8', newline='\n')
    run(work / 'tools/assemble_pr.py', '--work', work, '--pr-root', pr_root)
    print(json.dumps(values, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
