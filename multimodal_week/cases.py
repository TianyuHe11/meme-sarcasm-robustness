"""Prepare deterministic descriptive cases and an offline gallery for human confirmation."""
import argparse
import html
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .common import REVIEW, SEEDS, aligned, read_csv, save_json, sha, verify


def prepare(run,data,handoff,out):
    if out.exists():
        raise FileExistsError(out)
    manifest=json.loads((run/'manifest.json').read_text())
    if not manifest['completed'] or manifest['smoke']:
        raise ValueError('Full run required')
    contract=json.loads((REVIEW/'asset_contract.json').read_text())
    metadata=data/'validation/metadata.csv'
    verify(metadata,contract['validation_metadata_sha256'])
    meta=read_csv(metadata);ids=meta.sample_id.tolist();y=meta.sarcasm_binary.to_numpy()
    canonical=read_csv(REVIEW/'inputs/canonical.csv')
    noise=aligned(canonical[(canonical.perturbation=='char_substitute')&(canonical.rate==.2)],ids,y)
    sample_path=handoff/'assets/image_visual_handoff/sample_manifest.csv'
    verify(sample_path,contract['assets']['assets/image_visual_handoff/sample_manifest.csv'])
    samples=aligned(read_csv(sample_path),ids,y)
    arrays={};probabilities={}
    for model,cond in [('fusion','clean'),('text_mlp','clean'),('image_mlp','clean'),('fusion','char_substitute_20pct'),('text_mlp','char_substitute_20pct')]:
        frames=[]
        for seed in SEEDS:
            path=REVIEW/f'inputs/visual/image_mlp/clean/seed{seed}.csv' if model=='image_mlp' else run/f'predictions/{model}/{cond}/seed{seed}.csv'
            if model=='image_mlp':
                sources=json.loads((REVIEW/'inputs/sources.json').read_text())
                verify(path,sources[f'visual/image_mlp/clean/seed{seed}.csv']['sha256'])
            else:
                verify(path,manifest['output_sha256'][f'predictions/{model}/{cond}/seed{seed}.csv'])
            frames.append(aligned(read_csv(path),ids,y))
        arrays[model,cond]=np.stack([f.predicted_label.to_numpy() for f in frames])
        probabilities[model,cond]=np.stack([f.probability_1.to_numpy() for f in frames])
    def correct(model,condition='clean'):
        return (arrays[model,condition]==y).sum(axis=0)
    fc=correct('fusion');tc=correct('text_mlp');ic=correct('image_mlp')
    fn=correct('fusion','char_substitute_20pct');tn=correct('text_mlp','char_substitute_20pct')
    categories={
        'clean_fusion_correct_image_wrong':(fc==3)&(ic==0),
        'clean_fusion_wrong_image_correct':(fc==0)&(ic==3),
        'text_noise_hurts_text_fusion_stays_correct':(tc==3)&(tn==0)&(fc==3)&(fn==3),
        'text_noise_hurts_fusion':(fc==3)&(fn==0),
        'all_clean_controls_wrong':(fc==0)&(tc==0)&(ic==0),
        'text_noise_fixes_fusion':(fc==0)&(fn==3),
    }
    chosen=[];used=set();candidates={}
    for category,mask in categories.items():
        indices=np.flatnonzero(mask)
        candidates[category]=[ids[i] for i in indices]
        available=[int(i) for i in indices if ids[i] not in used]
        if available:
            i=available[0];chosen.append((category,i));used.add(ids[i])
    out.mkdir(parents=True,exist_ok=False)
    (out/'images').mkdir()
    records=[];cards=[]
    fig,axes=plt.subplots(2,3,figsize=(15,10))
    for ax in axes.ravel():
        ax.axis('off')
    for ax,(category,i) in zip(axes.ravel(),chosen):
        image_path=data/'validation'/meta.iloc[i].image_path
        verify(image_path,samples.iloc[i].image_sha256)
        target=out/'images'/image_path.name
        shutil.copyfile(image_path,target)
        row=dict(sample_id=ids[i],selection_category=category,true_label=int(y[i]),
            original_text=meta.iloc[i].text_input,perturbed_text=noise.iloc[i].perturbed_text,
            perturbation='char_substitute',rate=.2,perturbation_seed=2026,
            image_sha256=sha(target),human_confirmation='pending',human_reviewer='',human_review_note='')
        detail=[]
        for (model,cond),pred in arrays.items():
            key=model+('_noisy' if cond!='clean' else '_clean')
            row[key+'_labels']=' / '.join(str(int(v)) for v in pred[:,i])
            row[key+'_probabilities']=' / '.join(f'{v:.4f}' for v in probabilities[model,cond][:,i])
            detail.append(f'<tr><td>{html.escape(key)}</td><td>{row[key+"_labels"]}</td><td>{row[key+"_probabilities"]}</td></tr>')
        records.append(row)
        with Image.open(target) as im:
            ax.imshow(im.convert('RGB'))
        ax.set_title(f'{ids[i]} · dataset label {int(y[i])}\n{category.replace("_"," ")}',fontsize=10,wrap=True)
        cards.append(f'''<article><h2>{ids[i]} · dataset label {y[i]}</h2><p>{html.escape(category)}</p>
<img src="images/{target.name}" alt="Original meme for {ids[i]}"/>
<p><b>Original text</b>: {html.escape(row['original_text'])}</p><p><b>20% character substitution</b>: {html.escape(row['perturbed_text'])}</p>
<table><tr><th>Condition/model</th><th>Predictions: seeds 42 / 43 / 44</th><th>P(class 1)</th></tr>{''.join(detail)}</table>
<p><b>Human confirmation pending.</b> Confirm image/text correspondence, readability, and whether the dataset label is debatable. Do not alter the dataset label.</p></article>''')
    fig.tight_layout();fig.savefig(out/'contact_sheet.png',dpi=170,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(records).to_csv(out/'case_review.csv',index=False)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Multimodal case review</title>
<style>body{font:17px system-ui;max-width:1150px;margin:35px auto;padding:0 24px;color:#172a3a;background:#f7f9fb}article{background:white;padding:28px;margin:24px 0;border:1px solid #d0dae0;border-radius:10px}img{max-width:100%;max-height:650px;display:block;margin:auto}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:9px;border:1px solid #cbd5dc;text-align:left}p{overflow-wrap:anywhere}</style>
<h1>Descriptive examples — human confirmation pending</h1><p>Fixed validation predictions, no Test evaluation. 0 = not sarcastic; 1 = sarcastic.
One lexicographically first unused sample per prespecified prediction category. These selected cases are not prevalence estimates or proof of causal semantic reasoning.</p>'''+''.join(cards)+'</html>'
    (out/'index.html').write_text(page,encoding='utf-8')
    save_json(out/'selection.json',dict(rule='first unused sample in dataset order satisfying each all-three-seed category',
        candidates=candidates,selected=[dict(category=c,sample_id=ids[i]) for c,i in chosen],
        human_confirmation='pending',run_manifest_sha256=sha(run/'manifest.json'),
        output_sha256={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}))
    print(json.dumps([dict(category=c,sample_id=ids[i]) for c,i in chosen],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','data','handoff','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.run,a.data,a.handoff,a.out)
