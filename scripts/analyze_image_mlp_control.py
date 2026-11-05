"""Audit paired validation predictions, estimate uncertainty, and select review cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from evaluate_visual_handoff import sha256, verify_file
from summarize_visual_validation import read_csv, recount, require, save_csv


def audit(run, truth, fusion=False):
    import numpy as np
    state = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    require(state['completed'] and not state['smoke'] and state['n_samples'] == 699, 'Incomplete run')
    require(state['clean_reference_passed'] is True, 'Clean reference failed')
    require(not state['training_performed'] and not state['test_scored'], 'Wrong experiment scope')
    for relative, digest in state['output_sha256'].items():
        path = (run/relative).resolve()
        require(path.is_relative_to(run), 'Unsafe output path')
        verify_file(path, digest)
    ids = [r['sample_id'] for r in truth]
    y = [int(r['sarcasm_binary']) for r in truth]
    predictions, probabilities, metrics = {}, {}, {}
    conditions = [c['name'] for c in state['conditions']]
    for name in conditions:
        pp, qq = [], []
        for seed in [42, 43, 44]:
            folder = 'predictions_shared' if fusion else 'predictions'
            rows = read_csv(run/f'{folder}/{name}/seed{seed}.csv')
            require(list(rows[0]) == ['sample_id', 'true_label', 'predicted_label', 'probability_1',
                                     'model_name', 'split', 'seed'], 'Wrong shared schema')
            require([r['sample_id'] for r in rows] == ids, 'IDs/order differ')
            require([int(r['true_label']) for r in rows] == y, 'Ground truth differs')
            require({int(r['seed']) for r in rows} == {seed}, 'Seed differs')
            require({r['split'] for r in rows} == {'validation'}, 'Unexpected split')
            expected_model = 'distilbert_clip_frozen' if fusion else 'clip_frozen_mlp_image_only'
            require({r['model_name'] for r in rows} == {expected_model}, 'Wrong model')
            p = [int(r['predicted_label']) for r in rows]
            q = [float(r['probability_1']) for r in rows]
            require(all(0 <= v <= 1 for v in q), 'Invalid probability')
            require(p == [int(v >= 0.5) for v in q], 'Wrong threshold')
            pp.append(p)
            qq.append(q)
            metrics[(name, seed)] = recount(y, p)
        predictions[name], probabilities[name] = np.array(pp), np.array(qq)
    published = read_csv(run/'metrics.csv')
    require(len(published) == 24, 'Wrong metric count')
    for row in published:
        key = row['condition'], int(row['seed'])
        for metric, value in metrics[key].items():
            require(abs(float(row[metric])-value) < 1e-10, f'Metric mismatch: {key} {metric}')
        for metric in ['macro_f1', 'accuracy', 'f1_0', 'f1_1', 'recall_0', 'recall_1', 'precision_0', 'precision_1']:
            drop = metrics[('clean', key[1])][metric]-metrics[key][metric]
            require(abs(float(row['drop_'+metric])-drop) < 1e-10, 'Paired drop differs')
    aggregates = read_csv(run/'aggregate.csv')
    require(len(aggregates) == 8, 'Wrong aggregate count')
    for row in aggregates:
        for field, value in row.items():
            if not (field.endswith('_mean') or field.endswith('_std')):
                continue
            metric = field.rsplit('_', 1)[0]
            values = []
            for seed in [42, 43, 44]:
                if metric.startswith('drop_'):
                    key = metric[5:]
                    values.append(metrics[('clean', seed)][key]-metrics[(row['condition'], seed)][key])
                else:
                    values.append(metrics[(row['condition'], seed)][metric])
            expected = statistics.mean(values) if field.endswith('_mean') else statistics.stdev(values)
            require(abs(float(value)-expected) < 1e-10, 'Aggregate differs')
    return state, predictions, probabilities, metrics


def bootstrap_f1(y, pred, indices):
    # The same resampled IDs are used for every model, condition, and saved seed.
    import numpy as np
    yy, pp = y[indices][None, :, :], pred[:, indices]
    tn = np.sum((yy == 0) & (pp == 0), axis=-1)
    tp = np.sum((yy == 1) & (pp == 1), axis=-1)
    errors = np.sum(yy != pp, axis=-1)
    f0 = np.divide(2*tn, 2*tn+errors, out=np.zeros_like(tn, dtype=float), where=(2*tn+errors) != 0)
    f1 = np.divide(2*tp, 2*tp+errors, out=np.zeros_like(tp, dtype=float), where=(2*tp+errors) != 0)
    return ((f0+f1)/2).mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--fusion', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    from src.data.dataset import load_split

    control, fusion, bundle, data = [p.resolve() for p in [args.control, args.fusion, args.bundle, args.data]]
    out = control.parent/'analysis'
    require(not out.exists(), 'Analysis already exists; choose a fresh run')
    truth = read_csv(data/'validation/metadata.csv')
    y = np.array([int(r['sarcasm_binary']) for r in truth])
    cs, cp, cq, cm = audit(control, truth)
    fs, fp, fq, fm = audit(fusion, truth, fusion=True)
    verify_file(fusion/'manifest.json', cs['fusion_manifest_sha256'])
    verify_file(bundle/'bundle_manifest.json', cs['bundle_manifest_sha256'])
    verify_file(data/'validation/metadata.csv', cs['dataset_validation_metadata_sha256'])
    require(fs['dataset_validation_metadata_sha256'] == cs['dataset_validation_metadata_sha256'], 'Different data')
    image_linear = {r['condition']: r for r in read_csv(bundle/'image_reference/aggregate.csv')}
    conditions = [c['name'] for c in cs['conditions']]
    rng = np.random.default_rng(20261104)
    indices = rng.integers(0, len(y), size=(4000, len(y)))
    clean_delta_boot = bootstrap_f1(y, fp['clean'], indices)-bootstrap_f1(y, cp['clean'], indices)
    comparisons, seed_rows, counts = [], [], []
    for name in conditions:
        get_values = lambda scores, key: [scores[(name, seed)][key] for seed in [42, 43, 44]]
        row = {'condition': name, 'n_samples': 699, 'n_seeds': 3,
               'image_linear_macro_f1_mean': float(image_linear[name]['macro_f1_mean'])}
        for model, scores in [('image_mlp', cm), ('fusion', fm)]:
            for key in ['macro_f1', 'f1_0', 'f1_1', 'accuracy', 'recall_0']:
                values = get_values(scores, key)
                row[f'{model}_{key}_mean'] = statistics.mean(values)
                row[f'{model}_{key}_std'] = statistics.stdev(values)
            drops = [scores[('clean', s)]['macro_f1']-scores[(name, s)]['macro_f1'] for s in [42, 43, 44]]
            row[f'{model}_drop_macro_f1_mean'] = statistics.mean(drops)
        delta_boot = bootstrap_f1(y, fp[name], indices)-bootstrap_f1(y, cp[name], indices)
        row['fusion_minus_image_mlp_macro_f1'] = row['fusion_macro_f1_mean']-row['image_mlp_macro_f1_mean']
        row['paired_bootstrap_95ci_low'], row['paired_bootstrap_95ci_high'] = np.quantile(delta_boot, [.025, .975])
        row['image_drop_minus_fusion_drop'] = row['image_mlp_drop_macro_f1_mean']-row['fusion_drop_macro_f1_mean']
        row['drop_advantage_95ci_low'], row['drop_advantage_95ci_high'] = np.quantile(delta_boot-clean_delta_boot, [.025, .975])
        comparisons.append(row)
        for k, seed in enumerate([42, 43, 44]):
            seed_rows.append({'condition': name, 'seed': seed, 'image_mlp_macro_f1': cm[(name, seed)]['macro_f1'],
                'fusion_macro_f1': fm[(name, seed)]['macro_f1'],
                'fusion_minus_image_mlp': fm[(name, seed)]['macro_f1']-cm[(name, seed)]['macro_f1']})
            a, b = cp[name][k] == y, fp[name][k] == y
            for label in [0, 1]:
                mask = y == label
                counts.append({'condition': name, 'seed': seed, 'true_label': label, 'n': int(mask.sum()),
                    'both_correct': int((mask & a & b).sum()), 'image_only_correct': int((mask & a & ~b).sum()),
                    'fusion_only_correct': int((mask & ~a & b).sum()), 'both_wrong': int((mask & ~a & ~b).sum())})
    # Cases illustrate model behavior; they are not a completed human annotation.
    fa, ia = fp['clean'] == y, cp['clean'] == y
    groups = {
        'clean_fusion_helps_all_3_seeds': (~ia).all(axis=0) & fa.all(axis=0),
        'clean_fusion_hurts_all_3_seeds': ia.all(axis=0) & (~fa).all(axis=0),
        'occlusion25_rescue_all_3_seeds': (~fa).all(axis=0) & (fp['occlusion_25'] == y).all(axis=0),
        'gray_loses_class0_clean_majority_correct': (y == 0) & (fa.sum(axis=0) >= 2) & (fp['gray'] == 1).all(axis=0)}
    dataframe = load_split('validation', str(data))
    sample_pins = {r['sample_id']: r for r in read_csv(bundle/'sample_manifest.csv')}
    cases, selected = [], set()
    for category, mask in groups.items():
        candidates = np.flatnonzero(mask)
        # Deterministic: strongest mean clean confidence difference, then source row order.
        order = sorted(candidates, key=lambda i: (-abs(float(fq['clean'][:, i].mean()-cq['clean'][:, i].mean())), int(i)))
        for i in [v for v in order if v not in selected][:2]:
            selected.add(i)
            record = dataframe.iloc[int(i)]
            verify_file(Path(record['image_abspath']), sample_pins[record['sample_id']]['image_sha256'])
            case = {'case_id': len(cases)+1, 'category': category, 'sample_id': record['sample_id'],
                'true_label': int(y[i]), 'text_input': record['text_input'], 'image_abspath': record['image_abspath'],
                'human_semantic_review': 'pending; automatic behavior-based selection'}
            for model, preds, probs in [('image_mlp', cp, cq), ('fusion', fp, fq)]:
                for name in ['clean', 'occlusion_25', 'gray']:
                    case[f'{model}_{name}_predictions_42_43_44'] = '/'.join(map(str, preds[name][:, i]))
                    case[f'{model}_{name}_mean_p1'] = float(probs[name][:, i].mean())
            cases.append(case)
    out.mkdir()
    save_csv(out/'comparison.csv', comparisons)
    save_csv(out/'comparison_by_seed.csv', seed_rows)
    save_csv(out/'paired_correctness_by_class.csv', counts)
    save_csv(out/'review_cases.csv', cases)
    make_plot(out, comparisons, image_linear)
    report = {'passed': True, 'audited_prediction_sets': 48, 'rows_per_set': 699,
        'threshold': 0.5, 'training_performed': False, 'test_scored': False,
        'source_validation_sha256': sha256(data/'validation/metadata.csv'),
        'control_manifest_sha256': sha256(control/'manifest.json'), 'fusion_manifest_sha256': sha256(fusion/'manifest.json'),
        'analysis_script_sha256': sha256(Path(__file__)),
        'bootstrap': {'replicates': 4000, 'seed': 20261104, 'sampling': 'paired sample IDs with replacement; average F1 across saved seeds',
            'scope': 'conditional on these fixed checkpoints, this validation set, and one perturbation realization',
            'multiple_comparisons_adjusted': False, 'causal_or_confirmatory_claim': False},
        'case_population_counts': {k: int(v.sum()) for k, v in groups.items()}, 'cases_selected': len(cases),
        'human_semantic_review_completed': False}
    (out/'audit.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    for r in comparisons:
        print(f"{r['condition']:16s} image MLP {r['image_mlp_macro_f1_mean']:.6f}; fusion {r['fusion_macro_f1_mean']:.6f}; delta {r['fusion_minus_image_mlp_macro_f1']:+.6f}; CI [{r['paired_bootstrap_95ci_low']:+.6f}, {r['paired_bootstrap_95ci_high']:+.6f}]")


def make_plot(out, rows, image_linear):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    names = [r['condition'] for r in rows]
    for ax, key, title in zip(axes, ['macro_f1', 'f1_0'], ['Macro-F1', 'Class-0 F1 (not sarcastic)']):
        for model, label, color in [('image_mlp', 'Image MLP (768-512-2)', '#d97706'), ('fusion', 'Fusion MLP (1536-512-2)', '#1d4ed8')]:
            ax.errorbar(np.arange(len(rows)), [r[f'{model}_{key}_mean'] for r in rows],
                yerr=[r[f'{model}_{key}_std'] for r in rows], marker='o', capsize=3, label=label, color=color)
        ax.errorbar(np.arange(len(rows)), [float(image_linear[n][f'{key}_mean']) for n in names],
            yerr=[float(image_linear[n][f'{key}_std']) for n in names], marker='s', capsize=3,
            linestyle='--', color='#64748b', label='Image linear (team reference)')
        ax.set_ylabel(title)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=9)
    axes[1].set_xticks(range(len(rows)), names, rotation=25, ha='right')
    fig.suptitle('Same 699 validation samples, 3 saved seeds, mean +/- sample SD\nNo training or Test scoring; visual_v1 remains proposed')
    fig.tight_layout()
    fig.savefig(out/'three_model_comparison.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
