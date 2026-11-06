"""Add the hand-written record files to the built PR folder and regenerate results_manifest.json.

Usage: python -I -X utf8 assemble_pr.py --work <repro_20261105> --pr-root <PR_independent_reproduction_20261105>
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--pr-root', type=Path, required=True)
    args = parser.parse_args()
    work, pr_root = args.work.resolve(), args.pr_root.resolve()
    record = pr_root / 'Team_Review/multimodal/robustness_20261104/independent_reproduction_20261105'
    draft = work / 'draft'
    readme = (draft / 'README_draft.md').read_text(encoding='utf-8')
    tables = (draft / 'record_tables.md').read_text(encoding='utf-8').rstrip('\n')
    if readme.count('<!-- TABLES -->') != 1:
        raise ValueError('README draft must contain exactly one <!-- TABLES --> placeholder')
    (record / 'README.md').write_text(readme.replace('<!-- TABLES -->', tables), encoding='utf-8', newline='\n')
    shutil.copyfile(draft / 'per_seed_results_114.md', record / 'per_seed_results_114.md')
    (record / '.gitattributes').write_text(
        '# Keep reproduction evidence byte-identical on every platform (SHA256 values in results_manifest.json).\n* -text\n',
        encoding='utf-8', newline='\n')
    crosscheck = draft / 'independent_crosscheck.md'
    if crosscheck.is_file():
        shutil.copyfile(crosscheck, record / 'comparison/independent_crosscheck.md')
    for name in ('00_提交PR说明.md', 'PR_DESCRIPTION.md'):
        shutil.copyfile(draft / name, pr_root / name)
    subprocess.run([sys.executable, '-I', '-X', 'utf8', str(work / 'tools/build_pr_folder.py'), '--work', str(work),
                    '--dest', str(record), '--manifest-only'], check=True)
    subprocess.run([sys.executable, '-I', '-X', 'utf8', str(record / 'tools/verify_results_manifest.py'), str(record)], check=True)


if __name__ == '__main__':
    main()
