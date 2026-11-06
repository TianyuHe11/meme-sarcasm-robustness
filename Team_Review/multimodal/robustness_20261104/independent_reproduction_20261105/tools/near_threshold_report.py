"""List the predictions closest to the fixed 0.5 threshold (new vs reference) for every prediction group."""
import csv, sys
from pathlib import Path
handoff, new, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ref_dirs = {'visual_fusion': handoff/'repo/outputs/multimodal_visual/visual_v1_20261104/validation',
            'image_mlp_control': handoff/'repo/outputs/multimodal_visual/image_mlp_control_20261104/validation',
            'text_noise': handoff/'repo/outputs/multimodal_text/text_v1_20261104/validation'}
new_dirs = {'visual_fusion': new/'visual/validation', 'image_mlp_control': new/'image_mlp/validation', 'text_noise': new/'text/validation'}
V = ['clean','blur_sigma1','blur_sigma2','blur_sigma4','occlusion_10','occlusion_25','occlusion_40','gray']
T = ['clean','char_delete_05','char_delete_10','char_delete_20','char_substitute_05','char_substitute_10','char_substitute_20','word_delete_10','word_delete_20','word_delete_30','no_text']
items = [('visual_fusion','fusion',c,s,f'predictions_shared/{c}/seed{s}.csv') for c in V for s in (42,43,44)]
items += [('image_mlp_control','image_mlp',c,s,f'predictions/{c}/seed{s}.csv') for c in V for s in (42,43,44)]
items += [('text_noise',m,c,s,f'predictions/{m}/{c}/seed{s}.csv') for m in ('text_mlp','fusion') for c in T for s in (42,43,44)]
rows, close = [], []
for exp, model, cond, seed, rel in items:
    a = list(csv.DictReader(open(ref_dirs[exp]/rel, encoding='utf-8')))
    b = list(csv.DictReader(open(new_dirs[exp]/rel, encoding='utf-8')))
    for x, y in zip(a, b):
        pr, pn = float(x['probability_1']), float(y['probability_1'])
        m = min(abs(pr-0.5), abs(pn-0.5))
        if m < 1e-4:
            close.append({'experiment': exp, 'model': model, 'condition': cond, 'seed': seed, 'sample_id': y['sample_id'],
                          'true_label': y['true_label'], 'ref_p1': pr, 'new_p1': pn, 'abs_diff': abs(pr-pn),
                          'ref_pred': x['predicted_label'], 'new_pred': y['predicted_label'], 'min_margin': m})
close.sort(key=lambda r: r['min_margin'])
with open(out, 'x', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(close[0]) if close else ['note']); w.writeheader(); w.writerows(close or [{'note': 'none'}])
print('predictions within 1e-4 of 0.5 (either side):', len(close))
print('within 1e-5:', sum(r['min_margin'] < 1e-5 for r in close))
for r in close[:10]:
    print(r)
