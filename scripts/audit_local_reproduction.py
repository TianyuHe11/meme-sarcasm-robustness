"""Audit local feature caches and compare new predictions against the supplied run."""
from pathlib import Path
import csv
import hashlib
import importlib.metadata as md
import json
import math
import torch
from packaging.requirements import Requirement

root = Path(__file__).resolve().parents[1]
out = root/'outputs/reproduction/20261001_zhihan_rtx3080'
reference = root/'outputs/image/20261001_clip_vitb32_seed42'
local = root/'outputs/image/20261001_clip_vitb32_seed42_zhihan_rtx3080'
features = root/'features/clip_vitb32_pooler_zhihan_rtx3080'

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

truth = read_csv(root.parent/'validation/metadata.csv')
ref_rows = read_csv(reference/'predictions_validation.csv')
ref_metrics = json.loads((reference/'metrics_validation.json').read_text(encoding='utf-8'))
summary = {'reference_macro_f1': ref_metrics['macro_f1'], 'tolerance': 0.01, 'feature_checks': {}, 'comparisons': {}}
for split, n in [('train',5593),('validation',699)]:
    d = torch.load(features/f'{split}.pt', map_location='cpu', weights_only=True)
    rows = read_csv(root.parent/split/'metadata.csv')
    assert d['sample_id'] == [r['sample_id'] for r in rows]
    assert d['features'].shape == (n,768)
    assert d['features'].dtype == torch.float32
    assert d['labels'].tolist() == [int(r['sarcasm_binary']) for r in rows]
    assert torch.isfinite(d['features']).all()
    norms = d['features'].norm(dim=1)
    summary['feature_checks'][split] = {'shape':list(d['features'].shape), 'dtype':str(d['features'].dtype), 'ids_and_labels_match':True, 'all_finite':True, 'l2_norm_min':norms.min().item(),'l2_norm_max':norms.max().item(),'l2_norm_mean':norms.mean().item(),'sha256':sha(features/f'{split}.pt')}

for name, path in [('shared_checkpoint',out/'checkpoint_validation'),('independent_training',local),('independent_checkpoint',local/'reeval')]:
    rows = read_csv(path/'predictions_validation.csv')
    assert len(rows) == 699
    assert [r['sample_id'] for r in rows] == [r['sample_id'] for r in truth]
    assert all(int(r['true_label']) == int(t['sarcasm_binary']) for r,t in zip(rows,truth))
    assert all(math.isfinite(float(r['probability_1'])) and 0 <= float(r['probability_1']) <= 1 for r in rows)
    assert all(int(r['predicted_label']) == int(float(r['probability_1'])>=0.5) for r in rows)
    cm = [[0,0],[0,0]]
    for r in rows:
        cm[int(r['true_label'])][int(r['predicted_label'])] += 1
    f1 = [2*cm[i][i]/(2*cm[i][i]+cm[i][1-i]+cm[1-i][i]) for i in (0,1)]
    macro = sum(f1)/2
    metrics = json.loads((path/'metrics_validation.json').read_text(encoding='utf-8'))
    assert abs(macro - metrics['macro_f1']) <= 0.00000051
    changes = sum(r['predicted_label']!=s['predicted_label'] for r,s in zip(rows,ref_rows))
    prob_diff = [abs(float(r['probability_1'])-float(s['probability_1'])) for r,s in zip(rows,ref_rows)]
    summary['comparisons'][name] = {'macro_f1':macro,'accuracy':sum(cm[i][i] for i in (0,1))/699,'f1_0':f1[0],'f1_1':f1[1],'confusion_matrix':cm,'macro_f1_difference_from_reference':abs(macro-ref_metrics['macro_f1']),'within_team_tolerance':abs(macro-ref_metrics['macro_f1'])<=0.01,'changed_labels_vs_reference':changes,'max_probability_difference_vs_reference':max(prob_diff),'mean_probability_difference_vs_reference':sum(prob_diff)/699,'sha256':sha(path/'predictions_validation.csv')}

original_hashes = json.loads((out/'original_file_hashes.json').read_text(encoding='utf-8'))
summary['changed_original_files'] = [p for p,v in original_hashes.items() if sha(root/p)!=v['archive_sha256']]
assert not summary['changed_original_files'], summary['changed_original_files']
lock_errors = []
for line in (root/'requirements-lock.txt').read_text(encoding='utf-8').splitlines():
    line=line.strip()
    if not line or line.startswith(('#','--')): continue
    r=Requirement(line)
    if r.marker and not r.marker.evaluate(): continue
    if md.version(r.name) not in r.specifier: lock_errors.append(line)
summary['dependency_lock_mismatches']=lock_errors
assert not lock_errors
cache=root/'hf_cache/hub/models--openai--clip-vit-base-patch32'
ref=cache/'refs/3d74acf'
summary['resolved_clip_revision']=ref.read_text().strip() if ref.exists() else None
summary['preprocessor_files']={str(p.relative_to(cache)):sha(p) for p in cache.glob('snapshots/*/*') if p.is_file() and p.name in ['config.json','preprocessor_config.json','processor_config.json']}
summary['test_features_generated']=(features/'test.pt').exists()
summary['local_training_config']=json.loads((local/'config.json').read_text(encoding='utf-8'))
summary['local_saved_checkpoint_predictions_match_training']=(local/'predictions_validation.csv').read_bytes()==(local/'reeval/predictions_validation.csv').read_bytes()
assert summary['local_saved_checkpoint_predictions_match_training']
(out/'comparison.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(summary,indent=2,ensure_ascii=False))
