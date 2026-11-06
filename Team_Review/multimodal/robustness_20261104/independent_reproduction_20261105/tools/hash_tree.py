"""Write a SHA256 manifest (relative_path, size, sha256) for every file under ROOT.

Usage: python -I -X utf8 hash_tree.py ROOT OUT_TSV
Prints the number of files, total bytes and a tree digest (sha256 of the manifest text).
"""
import hashlib, sys
from pathlib import Path

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
rows = []
for path in sorted(p for p in root.rglob('*') if p.is_file()):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    rows.append(f"{path.relative_to(root).as_posix()}\t{path.stat().st_size}\t{digest}")
text = 'relative_path\tsize\tsha256\n' + '\n'.join(rows) + '\n'
out.write_text(text, encoding='utf-8', newline='\n')
print(f'root={root}')
print(f'files={len(rows)} bytes={sum(int(r.split(chr(9))[1]) for r in rows)}')
print(f'tree_digest_sha256={hashlib.sha256(text.encode("utf-8")).hexdigest()}')
