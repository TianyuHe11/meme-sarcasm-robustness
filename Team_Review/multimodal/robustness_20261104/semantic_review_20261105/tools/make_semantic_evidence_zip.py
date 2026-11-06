"""Pack the local semantic-review evidence (not for Git) into one ZIP plus a .sha256 file.

Contents: the private review set (sample IDs, labels, model behaviour), blind packets, raw workflow journals and return
values of the pilot, blind and adjudication runs, collected reviews, adjudication packets, analysis outputs, protocol,
drafts, figures, logs and tools. The 181 rendered view images (~80 MB, derived from dataset images) are NOT packed; they
are regenerated exactly by tools/render_review_views.py from the shared dataset (views/geometry.json is included).
Usage: python -I -X utf8 make_semantic_evidence_zip.py --work <repro_20261105> --zip <path.zip (must not exist)>
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

README = """Semantic review evidence - multimodal robustness handoff 2026-11-04 (reviewed 2026-11-05, AI-assisted, pending human confirmation)

Handoff ZIP SHA256 7e64decf4e2e5f0f130f0ae44f51808e8f6e15032385afc5760a24e15e6e1456 (code 036e0ad); dataset validation metadata
SHA256 bd4f211eefaf5af8ea49c7b815bad5eae469f4e27d6d9d967121d7b9c875414c (read-only, unchanged).

manifest/              private review set (181 samples: strata, labels, texts, model behaviour), selection summary, blind plan
blind/                 the 65 blind packets exactly as given to the annotators (anonymous keys, no labels or predictions)
reviews_pilot_v1/      superseded rubric-v1 pilot (6 items), not used in any statistic
reviews_raw/           workflow journals and return values (blind v2, adjudication), extracted per-packet results
reviews/               collected blind reviews by key, consensus table, agreement summary
adjudication_packets/  the 31 unblinded adjudication packets
analysis/              all-699 context statistics, near-duplicate captions, final per-sample records and stratum summaries
protocol/              analysis plan (fixed before results) and the exact workflow scripts (rubric v1 pilot, v2, adjudication)
draft/                 record sources (README draft, main-session core-case notes, final core verdicts)
figures/               core-case contact sheets
logs/                  logs of every step (hashes of plan/tools before results, post-hoc addition, builds)
tools/                 scripts used (selection, rendering, packets, collection, adjudication packets, analysis, tables)
views/geometry.json    crop/scale geometry of the rendered views; re-render the images with tools/render_review_views.py

The curated Git record is Team_Review/multimodal/robustness_20261104/semantic_review_20261105/ (see its README.md).
"""
SELECT = ['manifest', 'blind', 'reviews_pilot_v1', 'reviews_raw', 'reviews', 'adjudication_packets', 'analysis', 'protocol',
          'draft', 'figures', 'logs', 'tools']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--zip', type=Path, required=True)
    args = parser.parse_args()
    sr, target = (args.work / 'semantic_review').resolve(), args.zip.resolve()
    if target.exists():
        raise FileExistsError(target)
    top = 'semantic_review_evidence_20261105'
    files = []
    for name in SELECT:
        files += sorted(p for p in (sr / name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.append(sr / 'views/geometry.json')
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr(f'{top}/README_evidence.txt', README)
        for path in files:
            archive.write(path, f'{top}/{path.relative_to(sr).as_posix()}')
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    sidecar = target.with_name(target.name + '.sha256')
    sidecar.write_text(f'{digest}  {target.name}\n', encoding='utf-8', newline='\n')
    print(f'files={len(files) + 1} bytes={target.stat().st_size} testzip_first_bad={bad}')
    print(f'sha256={digest}')


if __name__ == '__main__':
    main()
