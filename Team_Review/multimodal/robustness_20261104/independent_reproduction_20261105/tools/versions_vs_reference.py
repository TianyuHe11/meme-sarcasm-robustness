"""Side-by-side package versions: handoff environment/versions.json (reference) vs this reproduction venv."""
import csv, json, sys
from pathlib import Path
ref = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
cap = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
pinned = {}
for line in Path(sys.argv[3]).read_text(encoding='utf-8').splitlines():
    line = line.strip()
    if line and not line.startswith('#') and '==' in line:
        name, version = line.split('==', 1)
        pinned[name.lower().replace('_', '-')] = version
pinned.update({'torch': '2.11.0 (README: install separately)', 'torchvision': '0.26.0 (README: install separately)'})
norm = lambda s: s.lower().replace('_', '-')
ref_pk = {norm(k): v for k, v in ref['packages'].items()}
new_pk = {norm(k): v for k, v in cap['packages'].items()}
rows = [{'package': 'python', 'pinned_in_requirements': '3.12 (README)', 'reference_2026_11_04': ref['python'],
         'reproduction_2026_11_05': cap['python_version'], 'same': ref['python'] == cap['python_version']},
        {'package': 'platform', 'pinned_in_requirements': '', 'reference_2026_11_04': ref['platform'],
         'reproduction_2026_11_05': cap['platform'], 'same': ref['platform'] == cap['platform']}]
for name in sorted(set(ref_pk) | set(new_pk)):
    rows.append({'package': name, 'pinned_in_requirements': pinned.get(name, ''),
                 'reference_2026_11_04': ref_pk.get(name, '(absent)'), 'reproduction_2026_11_05': new_pk.get(name, '(absent)'),
                 'same': ref_pk.get(name) == new_pk.get(name)})
with open(sys.argv[4], 'x', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    if not r['same']:
        print(f"{r['package']:20s} pinned={r['pinned_in_requirements']:38s} ref={r['reference_2026_11_04']:30s} new={r['reproduction_2026_11_05']}")
print('pinned packages all equal to reference:', all(r['same'] for r in rows if r['pinned_in_requirements'] and r['package'] not in ('python', 'torch', 'torchvision')))
