"""Independently reconcile a completed validation run and plot paired results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, tolerance=1e-10):
    return abs(float(a)-float(b)) <= tolerance


def recount(y, pred):
    tn = sum(a == b == 0 for a,b in zip(y,pred))
    fp = sum(a == 0 and b == 1 for a,b in zip(y,pred))
    fn = sum(a == 1 and b == 0 for a,b in zip(y,pred))
    tp = sum(a == b == 1 for a,b in zip(y,pred))
    ratio = lambda a,b: a/b if b else 0.0
    metrics = dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(y))
    for label,correct,wrong_pred,wrong_true in [(0,tn,fn,fp),(1,tp,fp,fn)]:
        metrics.update({f'precision_{label}':ratio(correct,correct+wrong_pred),
                        f'recall_{label}':ratio(correct,correct+wrong_true),
                        f'f1_{label}':ratio(2*correct,2*correct+wrong_pred+wrong_true)})
    metrics['macro_f1'] = (metrics['f1_0']+metrics['f1_1'])/2
    return metrics


def save_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    run, bundle = args.run_dir.resolve(), args.bundle.resolve()
    state = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    require(state['completed'] and not state['smoke'] and state['n_samples'] == 699, 'Not a completed full run')
    require(state['clean_reference_passed'] is True, 'Clean check did not pass')
    require(not state['training_performed'] and not state['test_scored'], 'Unexpected training/Test scope')
    for relative,digest in state['output_sha256'].items():
        require(sha256(run/relative) == digest, f'Output changed: {relative}')
    truth = read_csv(args.data/'validation/metadata.csv')
    ids, y = [r['sample_id'] for r in truth], [int(r['sarcasm_binary']) for r in truth]
    require(sha256(args.data/'validation/metadata.csv') == state['dataset_validation_metadata_sha256'], 'Source metadata changed')
    require(len(ids) == len(set(ids)) == 699, 'Wrong source sample count')
    shared_columns = ['sample_id','true_label','predicted_label','probability_1','model_name','split','seed']
    conditions = [c['name'] for c in state['conditions']]
    metrics_rows = read_csv(run/'metrics.csv')
    require(len(metrics_rows) == 24, 'Wrong number of metric records')
    results, predictions, probabilities = {}, {}, {}
    for condition in conditions:
        for seed in [42,43,44]:
            key = (seed,condition)
            rows = read_csv(run/f'predictions/{condition}/seed{seed}.csv')
            shared = read_csv(run/f'predictions_shared/{condition}/seed{seed}.csv')
            require(len(rows) == len(shared) == 699, 'Wrong prediction count')
            require(list(shared[0]) == shared_columns, 'Wrong shared schema')
            require([r['sample_id'] for r in rows] == ids, 'Sample IDs/order changed')
            require([int(r['true_label']) for r in rows] == y, 'Labels changed')
            require(all({k:r[k] for k in shared_columns} == s for r,s in zip(rows,shared)), 'Shared and extended predictions differ')
            require({int(r['seed']) for r in rows} == {seed}, 'Seed mismatch')
            require({r['condition'] for r in rows} == {condition}, 'Condition mismatch')
            require({r['split'] for r in rows} == {'validation'}, 'Unexpected split')
            prob = [float(r['probability_1']) for r in rows]
            pred = [int(r['predicted_label']) for r in rows]
            require(all(0 <= v <= 1 for v in prob), 'Invalid probability')
            require(pred == [int(v >= 0.5) for v in prob], 'Threshold mismatch')
            predictions[key], probabilities[key] = pred, prob
            results[key] = recount(y,pred)
    for row in metrics_rows:
        key = int(row['seed']),row['condition']
        for metric,value in results[key].items():
            require(close(row[metric],value), f'Metric mismatch: {key} {metric}')
        for metric in list(results[key]):
            if 'drop_'+metric in row:
                drop = results[key[0],'clean'][metric]-results[key][metric]
                require(close(row['drop_'+metric],drop), 'Paired drop mismatch')
    aggregate = read_csv(run/'aggregate.csv')
    for row in aggregate:
        for field,value in row.items():
            if field.endswith(('_mean','_std')):
                metric,kind = field.rsplit('_',1)
                source = [float(r[metric]) for r in metrics_rows if r['condition'] == row['condition']]
                expected = statistics.mean(source) if kind == 'mean' else statistics.stdev(source)
                require(close(value,expected), f'Aggregate mismatch: {field}')
    image = {r['condition']:r for r in read_csv(bundle/'image_reference/aggregate.csv')}
    comparison = [{
        'condition':row['condition'],
        'image_macro_f1_mean':float(image[row['condition']]['macro_f1_mean']),
        'image_macro_f1_std':float(image[row['condition']]['macro_f1_std']),
        'fusion_macro_f1_mean':float(row['macro_f1_mean']),
        'fusion_macro_f1_std':float(row['macro_f1_std']),
        'image_drop_mean':float(image[row['condition']]['drop_macro_f1_mean']),
        'fusion_drop_mean':float(row['drop_macro_f1_mean']),
        'fusion_minus_image_mean':float(row['macro_f1_mean'])-float(image[row['condition']]['macro_f1_mean'])
    } for row in aggregate]
    historical_drift = []
    repo = Path(__file__).resolve().parents[1]
    for seed in [42,43,44]:
        run_id = state['checkpoints'][str(seed)]['run_id']
        history = read_csv(repo/f'outputs/multimodal/{run_id}/predictions_validation.csv')
        require([r['sample_id'] for r in history] == ids, 'Historical IDs changed')
        old = [float(r['probability_1']) for r in history]
        current = probabilities[seed,'clean']
        historical_drift.append(dict(seed=seed,
            label_disagreements=sum(int(r['predicted_label']) != p for r,p in zip(history,predictions[seed,'clean'])),
            max_absolute_probability_drift=max(abs(a-b) for a,b in zip(old,current)),
            mean_absolute_probability_drift=statistics.mean(abs(a-b) for a,b in zip(old,current))))
    destination = run/'analysis'
    destination.mkdir(exist_ok=False)
    save_csv(destination/'verified_comparison.csv',comparison)
    save_csv(destination/'historical_clean_prediction_drift.csv',historical_drift)
    audit = {'passed':True,'prediction_files':24,'shared_prediction_files':24,'rows_per_file':699,
             'prediction_rows':16776,'metric_records':24,'aggregate_records':len(aggregate),
             'original_outputs_hash_checked':len(state['output_sha256']),
             'source_validation_metadata_unchanged':True,
             'gray_true_negative_counts':{str(s):results[s,'gray']['tn'] for s in [42,43,44]},
             'gray_predicted_zero_counts':{str(s):predictions[s,'gray'].count(0) for s in [42,43,44]},
             'historical_clean_drift':historical_drift,
             'method':'Independent confusion-count formulas; sample SD ddof=1; no model fitting',
             'training_performed':False,'test_scored':False}
    with (destination/'audit.json').open('x',encoding='utf-8') as stream:
        json.dump(audit,stream,indent=2)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fusion = {r['condition']:r for r in aggregate}
    for metric,title in [('macro_f1','Macro F1'),('f1_0','Class 0 F1')]:
        fig,axes = plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
        for ax,names,x,xlabel in [
            (axes[0],['clean','blur_sigma1','blur_sigma2','blur_sigma4'],[0,1,2,4],'Blur sigma in pixels at 224 x 224'),
            (axes[1],['clean','occlusion_10','occlusion_25','occlusion_40'],[0,10,25,40],'Target occluded area (%)')]:
            for source,label,color in [(image,'Image linear head','#26648e'),(fusion,'Fusion MLP','#bc5a26')]:
                ax.errorbar(x,[float(source[n][metric+'_mean']) for n in names],
                            yerr=[float(source[n][metric+'_std']) for n in names],
                            marker='o',capsize=3,label=label,color=color)
            ax.set_xlabel(xlabel)
            ax.set_xticks(x)
        for source,label,color,offset in [(image,'Image linear head','#26648e',-0.18),(fusion,'Fusion MLP','#bc5a26',0.18)]:
            axes[2].bar([offset,1+offset],[float(source[n][metric+'_mean']) for n in ['clean','gray']],
                        yerr=[float(source[n][metric+'_std']) for n in ['clean','gray']],
                        width=.34,capsize=3,label=label,color=color)
        axes[2].set_xticks([0,1],['Clean','Gray RGB 128'])
        for ax in axes:
            ax.set_ylim(0,1)
            ax.set_ylabel(title)
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
        axes[0].legend(fontsize=9)
        fig.suptitle(f'Validation 699 samples | seeds 42, 43, 44 | {title} mean and sample SD')
        fig.savefig(destination/f'visual_{metric}_comparison.png',dpi=180)
        plt.close(fig)
    print(json.dumps(audit,indent=2))
    for row in comparison:
        print(f"{row['condition']:15s} image={row['image_macro_f1_mean']:.6f} fusion={row['fusion_macro_f1_mean']:.6f} "
              f"image_drop={row['image_drop_mean']:+.6f} fusion_drop={row['fusion_drop_mean']:+.6f}")


if __name__ == '__main__':
    main()
