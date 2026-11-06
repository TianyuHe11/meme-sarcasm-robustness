"""Check every file of this reproduction record against results_manifest.json (stdlib only).

Usage (from anywhere): python verify_results_manifest.py [RECORD_DIR]
RECORD_DIR defaults to the parent of this tools/ folder. Exit code 0 = all files match and none are missing/extra.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    document = json.loads((root / 'results_manifest.json').read_text(encoding='utf-8'))
    manifest, excluded = document['files'], set(document.get('excluded', []))
    bad, missing = [], []
    for rel, entry in manifest.items():
        path = root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != entry['sha256']:
                bad.append(rel)
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()} - {'results_manifest.json'} - excluded
    extra = sorted(on_disk - set(manifest))
    print(f'checked={len(manifest)} mismatched={len(bad)} missing={len(missing)} extra={len(extra)}')
    for label, items in (('MISMATCH', bad), ('MISSING', missing), ('EXTRA', extra)):
        for item in items:
            print(f'  {label}: {item}')
    return 0 if not (bad or missing or extra) else 1


if __name__ == '__main__':
    raise SystemExit(main())
