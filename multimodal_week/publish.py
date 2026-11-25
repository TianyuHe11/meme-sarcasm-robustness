"""Prepare small local/Git evidence; does not publish to any service."""
import argparse
import gzip
import json
import shutil
from pathlib import Path

from .common import REVIEW, save_json, sha, verify


def package(run,cases):
    manifest=json.loads((run/'manifest.json').read_text())
    if not manifest['completed'] or manifest['smoke']:
        raise ValueError('Completed full validation run required')
    out=REVIEW/'evidence';out.mkdir(parents=True,exist_ok=False)
    for rel,digest in manifest['output_sha256'].items():
        verify(run/rel,digest)
        if rel.startswith('features/'):
            continue
        target=out/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if rel.startswith('predictions/'):
            target=Path(str(target)+'.gz')
            target.write_bytes(gzip.compress((run/rel).read_bytes(),compresslevel=9,mtime=0))
            verify(out/rel,digest)
        else:
            shutil.copyfile(run/rel,target)
    shutil.copyfile(run/'manifest.json',out/'manifest.json')
    dest=REVIEW/'cases';dest.mkdir(exist_ok=False)
    for name in ('case_review.csv','selection.json'):
        shutil.copyfile(cases/name,dest/name)
    save_json(out/'compression_manifest.json',dict(format='individually gzip-compressed prediction CSVs; mtime=0',
        validation='Original manifest hashes apply to decompressed bytes.',
        omitted='Intermediate feature tensors; available in local full run or reproduced from pinned assets.',
        files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}))
    print(f'Prepared {sum(p.stat().st_size for p in out.rglob("*") if p.is_file())/1e6:.2f} MB of reproducible evidence.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--cases',type=Path,required=True)
    a=p.parse_args();package(a.run,a.cases)
