"""Generic read-only comparison of two result directories (reference vs new).

For every relative path present in either directory: presence, SHA256 equality, and for CSV files a
cell-by-cell comparison (max absolute numeric difference, count of differing cells, text mismatches).
Writes a CSV report to --report (must not exist) and prints a short summary.

Usage: python -I -X utf8 compare_dirs.py --ref DIR --new DIR --report OUT.csv [--ignore NAME ...]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.reader(stream))


def as_float(value):
    try:
        return float(value)
    except ValueError:
        return None


def compare_csv(a: Path, b: Path) -> dict:
    ra, rb = read_csv(a), read_csv(b)
    out = {'csv_rows_ref': len(ra), 'csv_rows_new': len(rb), 'csv_header_equal': (ra[:1] == rb[:1])}
    max_diff, n_diff, n_text = 0.0, 0, 0
    for row_a, row_b in zip(ra[1:], rb[1:]):
        for x, y in zip(row_a, row_b):
            if x == y:
                continue
            fx, fy = as_float(x), as_float(y)
            if fx is not None and fy is not None:
                d = abs(fx - fy)
                if d > 0:
                    n_diff += 1
                    max_diff = max(max_diff, d)
            else:
                n_text += 1
        if len(row_a) != len(row_b):
            n_text += 1
    out.update(csv_numeric_cells_different=n_diff, csv_max_abs_numeric_diff=max_diff, csv_text_cells_different=n_text)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', type=Path, required=True)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--ignore', action='append', default=[])
    args = parser.parse_args()
    ref, new = args.ref.resolve(), args.new.resolve()
    rel = lambda root: {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
                        and not any(part in args.ignore for part in p.relative_to(root).parts)}
    paths = sorted(rel(ref) | rel(new))
    rows = []
    for path in paths:
        a, b = ref / path, new / path
        row = {'relative_path': path, 'in_ref': a.is_file(), 'in_new': b.is_file()}
        if a.is_file() and b.is_file():
            row['bytes_identical'] = sha256(a) == sha256(b)
            if path.endswith('.csv') and not row['bytes_identical']:
                row.update(compare_csv(a, b))
        rows.append(row)
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with args.report.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    both = [r for r in rows if r['in_ref'] and r['in_new']]
    print(f'ref={ref}\nnew={new}')
    print(f'files: union={len(rows)} both={len(both)} identical={sum(r["bytes_identical"] for r in both)} '
          f'only_ref={sum(r["in_ref"] and not r["in_new"] for r in rows)} only_new={sum(r["in_new"] and not r["in_ref"] for r in rows)}')
    for r in rows:
        if not (r['in_ref'] and r['in_new']) or not r.get('bytes_identical'):
            extra = {k: v for k, v in r.items() if k.startswith('csv_')}
            print(f"  DIFF {r['relative_path']}: in_ref={r['in_ref']} in_new={r['in_new']} {extra}")


if __name__ == '__main__':
    main()
