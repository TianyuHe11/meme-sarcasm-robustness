"""Audit prediction-level evidence and compute paired conditional validation statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .common import REVIEW, CONDITIONS, SEEDS, aligned, bootstrap_scores, canonical_inputs, condition_fields, f1, read_csv, save_json, sha, verify


def analyze(run, out):
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest['completed'] or manifest['smoke'] or manifest['n_samples'] != 699 or manifest['test_scored'] or manifest['training_performed']:
        raise ValueError('Only a completed full validation run is eligible')
    sources = json.loads((REVIEW / 'inputs/sources.json').read_text(encoding='utf-8'))
    contract = json.loads((REVIEW / 'asset_contract.json').read_text(encoding='utf-8'))
    verify(REVIEW / 'inputs/sources.json', contract['source_snapshot_sha256'])
    verify(REVIEW / 'asset_contract.json', manifest['asset_contract_sha256'])
    for rel, record in sources.items():
        verify(REVIEW / 'inputs' / rel, record['sha256'])
    for rel, digest in manifest['output_sha256'].items():
        if not rel.startswith('features/'):
            verify(run / rel, digest)
    canonical = read_csv(REVIEW / 'inputs/canonical.csv')
    first = canonical[(canonical.perturbation == 'char_delete') & (canonical.rate == .05)]
    metadata = first[['sample_id', 'true_label', 'original_text']].rename(columns={'true_label':'sarcasm_binary','original_text':'text_input'})
    ids, y, texts = canonical_inputs(REVIEW / 'inputs/canonical.csv', metadata)
    pool, files = {}, {}
    def add(model, condition, seed, frame, source):
        frame = aligned(frame, ids, y)
        if not frame.predicted_label.isin([0,1]).all():
            raise ValueError('Invalid prediction label')
        if not np.isfinite(frame.probability_1).all() or not frame.probability_1.between(0,1).all():
            raise ValueError('Invalid probability')
        if not np.array_equal((frame.probability_1.to_numpy() >= .5).astype(int), frame.predicted_label):
            raise ValueError('Threshold mismatch')
        key = model, condition, int(seed)
        if key in pool:
            raise ValueError('Duplicate prediction set')
        pool[key] = frame
        files['|'.join(map(str,key))] = source
    for model in ('fusion','text_mlp'):
        for cond in CONDITIONS:
            for seed in SEEDS:
                rel = f'predictions/{model}/{cond}/seed{seed}.csv'
                frame = aligned(read_csv(run / rel), ids, y)
                expected_text_hash = [hashlib.sha256(t.encode()).hexdigest() for t in texts[cond]]
                if frame.input_text_sha256.tolist() != expected_text_hash:
                    raise ValueError('Exported input hashes differ from canonical texts')
                ck = manifest['checkpoints'][f'{model}_{seed}']
                for col, expected in [('model',model),('model_name',ck['config']['model_name']),('split','validation'),('seed',seed),('condition',cond),('perturbation_seed',2026),('protocol_sha256',manifest['protocol_sha256']),('checkpoint_sha256',ck['sha256'])]:
                    if set(frame[col]) != {expected}:
                        raise ValueError(f'Export metadata mismatch: {col}')
                for col,expected in condition_fields(cond).items():
                    if set(frame[col])!={expected}:
                        raise ValueError(f'Export condition mismatch: {col}')
                add(model,cond,seed,frame,rel)
    visual = ['clean','blur_sigma1','blur_sigma2','blur_sigma4','occlusion_10','occlusion_25','occlusion_40','gray']
    for seed in SEEDS:
        for model in ('fusion','image_mlp'):
            for cond in visual:
                if model=='fusion' and cond=='clean':
                    continue
                rel=f'visual/{model}/{cond}/seed{seed}.csv'
                add(model,cond,seed,read_csv(REVIEW/'inputs'/rel),rel)
        for model in ('image_linear','text_frozen'):
            rel=f'{model}_clean_seed{seed}.csv'
            add(model,'clean',seed,read_csv(REVIEW/'inputs'/rel),rel)
    add('text_finetuned','clean',42,read_csv(REVIEW/'inputs/text_finetuned_clean.csv'),'text_finetuned_clean.csv')
    formal_clean_checks=[]
    for model in ('text_frozen','text_finetuned'):
        noise=read_csv(REVIEW / f'inputs/{model}_noise.csv')
        if set(noise.condition)!=set(CONDITIONS[1:]) or len(noise)!=6291:
            raise ValueError('Incomplete formal text noise evidence')
        for cond in CONDITIONS[1:]:
            frame=aligned(noise[noise.condition==cond], ids, y)
            if frame.perturbed_text.tolist()!=texts[cond] or frame.original_text.tolist()!=texts['clean']:
                raise ValueError('Formal text prediction input mismatch')
            clean=pool[model,'clean',42]
            label_diff=int((frame.clean_predicted_label.to_numpy()!=clean.predicted_label.to_numpy()).sum())
            prob_diff=float(np.max(np.abs(frame.clean_probability_1.to_numpy()-clean.probability_1.to_numpy())))
            formal_clean_checks.append(dict(model=model,condition=cond,label_differences=label_diff,max_probability_difference=prob_diff,probability_tolerance=1e-6))
            # Formal text reruns have float32 inference differences up to 4.47e-7,
            # but identical labels; preserve both source files and record this explicitly.
            if label_diff or prob_diff>1e-6:
                raise ValueError('Formal text clean baseline mismatch')
            frame=frame.rename(columns={'perturbed_predicted_label':'predicted_label','perturbed_probability_1':'probability_1'})
            add(model,cond,42,frame,f'{model}_noise.csv')
    rows=[]
    for (model,cond,seed),frame in pool.items():
        pred=frame.predicted_label.to_numpy()
        before=pool[model,'clean',seed]
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        value=float(f1(y,pred))
        independent=f1_score(y,pred,average='macro',labels=[0,1],zero_division=0)
        if abs(value-independent)>1e-12:
            raise ValueError('Independent metric recomputation failed')
        rows.append(dict(model=model,condition=cond,seed=seed,n=699,macro_f1=value,
            accuracy=accuracy_score(y,pred),f1_class0=f1_score(y,pred,pos_label=0,zero_division=0),
            f1_class1=f1_score(y,pred,pos_label=1,zero_division=0),roc_auc=roc_auc_score(y,frame.probability_1),
            tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
            flip_rate=float((pred!=before.predicted_label.to_numpy()).mean()),
            mean_abs_probability_change=float(np.abs(frame.probability_1.to_numpy()-before.probability_1.to_numpy()).mean()),
            drop_macro_f1=float(f1(y,before.predicted_label.to_numpy())-value)))
    metrics=pd.DataFrame(rows)
    rng=np.random.default_rng(20261125)
    indices=rng.integers(0,len(y),size=(4000,len(y)))
    aggregate=[]
    distributions={}
    def scores(model,condition,seeds):
        key=model,condition,tuple(seeds)
        if key not in distributions:
            predictions=np.stack([pool[model,condition,s].predicted_label.to_numpy() for s in seeds])
            distributions[key]=bootstrap_scores(y,predictions,indices)
        return distributions[key]
    for (model,cond),group in metrics.groupby(['model','condition'],sort=False):
        seeds=group.seed.astype(int).tolist()
        low,high=np.quantile(scores(model,cond,seeds),[.025,.975])
        row=dict(model=model,condition=cond,n_seeds=len(seeds),seeds=','.join(map(str,seeds)),n_samples=699,
            macro_f1_mean=float(group.macro_f1.mean()),macro_f1_sd=float(group.macro_f1.std(ddof=1)) if len(seeds)>1 else None,
            macro_f1_ci_low=float(low),macro_f1_ci_high=float(high))
        for col in ['accuracy','f1_class0','f1_class1','roc_auc','flip_rate','mean_abs_probability_change','drop_macro_f1']:
            row[col+'_mean']=float(group[col].mean())
        aggregate.append(row)
    comparisons=[]
    def compare(name,a,ac,b,bc,seeds):
        da=scores(a,ac,seeds); db=scores(b,bc,seeds)
        low,high=np.quantile(da-db,[.025,.975])
        av=float(np.mean([f1(y,pool[a,ac,s].predicted_label.to_numpy()) for s in seeds]))
        bv=float(np.mean([f1(y,pool[b,bc,s].predicted_label.to_numpy()) for s in seeds]))
        comparisons.append(dict(comparison=name,model_a=a,condition_a=ac,model_b=b,condition_b=bc,
            seeds=','.join(map(str,seeds)),n_seeds=len(seeds),n_samples=699,macro_f1_a=av,macro_f1_b=bv,
            delta=av-bv,ci_low=float(low),ci_high=float(high),interval_excludes_zero=bool(low>0 or high<0)))
    for b in ('text_mlp','image_mlp','image_linear','text_frozen'):
        compare('clean_fusion_vs_'+b,'fusion','clean',b,'clean',SEEDS)
    compare('clean_fusion_vs_text_finetuned_seed42','fusion','clean','text_finetuned','clean',(42,))
    for cond in CONDITIONS[1:]:
        compare(cond+'_fusion_vs_text_mlp','fusion',cond,'text_mlp',cond,SEEDS)
        for b in ('text_frozen','text_finetuned'):
            compare(cond+'_fusion_vs_'+b+'_seed42','fusion',cond,b,cond,(42,))
        compare(cond+'_fusion_change_from_clean','fusion',cond,'fusion','clean',SEEDS)
    for cond in visual[1:]:
        compare(cond+'_fusion_vs_image_mlp','fusion',cond,'image_mlp',cond,SEEDS)
        compare(cond+'_fusion_vs_clean_text_mlp','fusion',cond,'text_mlp','clean',SEEDS)
        compare(cond+'_fusion_vs_clean_text_frozen','fusion',cond,'text_frozen','clean',SEEDS)
    out.mkdir(parents=True,exist_ok=False)
    metrics.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(aggregate).to_csv(out/'aggregate.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    majority=np.ones(len(y),dtype=int)
    audit=dict(passed=True,split='validation',n_samples=len(y),class_counts={str(k):int((y==k).sum()) for k in (0,1)},
        n_prediction_sets=len(pool),n_prediction_rows=len(pool)*len(y),new_prediction_sets=60,new_prediction_rows=41940,
        validation_only=True,test_scored=False,training_performed=False,
        bootstrap=dict(n_resamples=4000,seed=20261125,unit='sample_id',seed_handling='mean per fixed checkpoint macro-F1',
            interval='percentile 95%, uncorrected, conditional on selected validation checkpoints and one noise realization'),
        majority_accuracy=float((y==1).mean()),majority_macro_f1=float(f1(y,majority)),
        manifest_sha256=sha(run/'manifest.json'),prediction_sources=files,formal_text_clean_parity=formal_clean_checks,
        full_inference_rerun_models=['fusion','text_mlp'],archived_predictions=['image_mlp','image_linear','text_frozen','text_finetuned'],
        output_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    save_json(out/'audit.json',audit)
    print(f'Audited {len(pool)} prediction sets; {len(comparisons)} paired comparisons; all metrics independently checked.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    analyze(args.run,args.out)
