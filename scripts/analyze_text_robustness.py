"""Recount all text-noise predictions and verify every derived string and input hash."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_visual_handoff import sha256, verify_file
from summarize_visual_validation import read_csv, recount, require, save_csv
from analyze_image_mlp_control import bootstrap_f1
from src.evaluation.text_perturbations import fingerprint, perturb_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--image-control', type=Path, required=True)
    parser.add_argument('--fusion-reference', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from src.data.dataset import load_split
    run, data, bundle, control, reference = [p.resolve() for p in
        [args.run, args.data, args.bundle, args.image_control, args.fusion_reference]]
    out = run.parent/'analysis'
    require(not out.exists(), 'Choose a fresh analysis destination')
    state = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    require(state['completed'] and not state['smoke'] and state['n_samples'] == 699, 'Incomplete full run')
    require(state['clean_reference_passed'] is True and state['clean_feature_parity']['passed'], 'Clean checks failed')
    require(not state['training_performed'] and not state['test_scored'], 'Wrong experiment scope')
    for relative, digest in state['output_sha256'].items():
        path = (run/relative).resolve()
        require(path.is_relative_to(run), 'Unsafe output path')
        verify_file(path, digest)
    for relative, digest in state['source_sha256'].items():
        verify_file(ROOT/relative, digest)
    verify_file(data/'validation/metadata.csv', state['dataset_validation_metadata_sha256'])
    verify_file(bundle/'bundle_manifest.json', state['bundle_manifest_sha256'])
    verify_file(bundle/'features/clean.pt', state['image_clean_features_sha256'])
    verify_file(reference/'manifest.json', state['fusion_reference_manifest_sha256'])
    image_state = json.loads((control/'manifest.json').read_text())
    require(image_state['completed'] and image_state['clean_reference_passed'], 'Image reference is not complete')
    require(image_state['dataset_validation_metadata_sha256'] == state['dataset_validation_metadata_sha256'], 'Different image data')
    require(image_state['bundle_manifest_sha256'] == state['bundle_manifest_sha256'], 'Different image cache')
    verify_file(control/'aggregate.csv', image_state['output_sha256']['aggregate.csv'])
    image = next(r for r in read_csv(control/'aggregate.csv') if r['condition'] == 'clean')
    truth = load_split('validation', str(data))
    ids, labels, texts = truth.sample_id.tolist(), truth.sarcasm_binary.tolist(), truth.text_input.tolist()
    y = np.array(labels)
    protocol = state['protocol']
    require(fingerprint(protocol) == state['protocol_fingerprint'], 'Protocol fingerprint differs')
    metrics_rows, aggregate_rows = read_csv(run/'metrics.csv'), read_csv(run/'aggregate.csv')
    conditions = state['conditions']
    require(len(metrics_rows) == 66 and len(aggregate_rows) == 22, 'Wrong result count')
    metrics, predictions, probabilities, details = {}, {}, {}, {}
    for condition in conditions:
        name = condition['name']
        records = [json.loads(line) for line in (run/f'texts/{name}.jsonl').read_text(encoding='utf-8').splitlines()]
        require([r['sample_id'] for r in records] == ids, 'Derived text IDs/order differ')
        for row, sid, text in zip(records, ids, texts):
            transformed, info = perturb_text(text, sid, condition, protocol)
            require(row['original_text'] == text and row['perturbed_text'] == transformed, 'Derived text differs from protocol')
            require(all(row[k] == v for k, v in info.items()), 'Recorded positions/counts differ')
            for key, value in [('original_text', text), ('perturbed_text', transformed)]:
                require(row[key+'_sha256'] == hashlib.sha256(value.encode()).hexdigest(), 'Text hash differs')
        details[name] = records
        payload = torch.load(run/f'features/{name}.pt', map_location='cpu', weights_only=True)
        require(payload['sample_id'] == ids and payload['labels'].tolist() == labels, 'Feature alignment differs')
        require(payload['features'].shape == (699, 768) and payload['features'].dtype == torch.float32
                and bool(torch.isfinite(payload['features']).all()), 'Invalid features')
        require(payload['condition'] == condition and payload['protocol_fingerprint'] == state['protocol_fingerprint']
                and payload['smoke'] is False, 'Feature provenance differs')
        for model in ['text_mlp', 'fusion']:
            pp, qq = [], []
            expected_name = 'distilbert_frozen_mlp_text_only' if model == 'text_mlp' else 'distilbert_clip_frozen'
            for seed in [42, 43, 44]:
                rows = read_csv(run/f'predictions/{model}/{name}/seed{seed}.csv')
                require(list(rows[0]) == ['sample_id', 'true_label', 'predicted_label', 'probability_1',
                    'model_name', 'split', 'seed'], 'Wrong prediction schema')
                require([r['sample_id'] for r in rows] == ids and [int(r['true_label']) for r in rows] == labels, 'Prediction alignment differs')
                require({int(r['seed']) for r in rows} == {seed} and {r['split'] for r in rows} == {'validation'}, 'Wrong seed/split')
                require({r['model_name'] for r in rows} == {expected_name}, 'Wrong model')
                p, q = [int(r['predicted_label']) for r in rows], [float(r['probability_1']) for r in rows]
                require(all(0 <= v <= 1 for v in q) and p == [int(v >= .5) for v in q], 'Probability/threshold differs')
                metrics[model, name, seed] = recount(labels, p)
                pp.append(p)
                qq.append(q)
            predictions[model, name], probabilities[model, name] = np.array(pp), np.array(qq)
    for row in metrics_rows:
        model, name, seed = row['model'], row['condition'], int(row['seed'])
        for key, value in metrics[model, name, seed].items():
            require(abs(float(row[key])-value) < 1e-10, f'Metric mismatch: {model} {name} {seed} {key}')
        for key in ['macro_f1', 'accuracy', 'f1_0', 'f1_1', 'precision_0', 'precision_1', 'recall_0', 'recall_1']:
            expected = metrics[model, 'clean', seed][key]-metrics[model, name, seed][key]
            require(abs(float(row['drop_'+key])-expected) < 1e-10, 'Paired clean drop differs')
        k = seed-42
        before, after = probabilities[model, 'clean'][k], probabilities[model, name][k]
        diagnostics = {'flip_rate': np.mean((before >= .5) != (after >= .5)),
            'mean_abs_probability_change': np.abs(after-before).mean(), 'mean_signed_probability_change': (after-before).mean()}
        for key, value in diagnostics.items():
            require(abs(float(row[key])-value) < 1e-7, 'Probability diagnostic differs')
    for row in aggregate_rows:
        group = [r for r in metrics_rows if r['model'] == row['model'] and r['condition'] == row['condition']]
        require(sorted(int(r['seed']) for r in group) == [42, 43, 44], 'Missing seed')
        for field, value in row.items():
            if field.endswith('_mean') or field.endswith('_std'):
                key = field.rsplit('_', 1)[0]
                values = [float(r[key]) for r in group]
                expected = statistics.mean(values) if field.endswith('_mean') else statistics.stdev(values)
                require(abs(float(value)-expected) < 1e-10, 'Aggregate differs')
    changes = read_csv(run/'effective_text_changes.csv')
    for row in changes:
        group = details[row['condition']]
        for field, key in [('text_changed', 'changed'), ('token_input_changed', 'token_input_changed'),
                           ('truncated', 'truncated'), ('no_text', 'output_is_no_text'),
                           ('eligible_units', 'eligible_units'), ('changed_units', 'changed_units')]:
            require(int(row[field]) == sum(r[key] for r in group), 'Effective change count differs')
    clean_drift = []
    for seed in [42, 43, 44]:
        previous = read_csv(reference/f'predictions_shared/clean/seed{seed}.csv')
        k = seed-42
        old = np.array([int(r['predicted_label']) for r in previous])
        old_q = np.array([float(r['probability_1']) for r in previous])
        clean_drift.append({'seed': seed, 'label_disagreements': int(np.sum(old != predictions['fusion', 'clean'][k])),
            'max_abs_probability_difference': float(np.abs(old_q-probabilities['fusion', 'clean'][k]).max())})
    rng = np.random.default_rng(20261104)
    indices = rng.integers(0, len(y), size=(4000, len(y)))
    boot_clean = {m: bootstrap_f1(y, predictions[m, 'clean'], indices) for m in ['text_mlp', 'fusion']}
    comparison = []
    for row in aggregate_rows:
        model, name = row['model'], row['condition']
        drop = boot_clean[model]-bootstrap_f1(y, predictions[model, name], indices)
        low, high = np.quantile(drop, [.025, .975])
        comparison.append({**row, 'drop_macro_f1_paired_95ci_low': float(low), 'drop_macro_f1_paired_95ci_high': float(high)})
    cases = []
    for name in ['char_substitute_20', 'word_delete_30', 'no_text']:
        clean, after = predictions['fusion', 'clean'] == y, predictions['fusion', name] == y
        for outcome, mask in [('breaks_all_3_seeds', clean.all(axis=0) & (~after).all(axis=0)),
                              ('corrects_all_3_seeds', (~clean).all(axis=0) & after.all(axis=0))]:
            candidates = np.flatnonzero(mask)
            if not len(candidates):
                continue
            i = max(candidates, key=lambda j: (float(np.abs(probabilities['fusion', name][:, j]-probabilities['fusion', 'clean'][:, j]).mean()), -int(j)))
            cases.append({'condition': name, 'outcome': outcome, 'population_count': len(candidates),
                'sample_id': ids[i], 'true_label': labels[i], 'original_text': texts[i],
                'perturbed_text': details[name][i]['perturbed_text'],
                'clean_predictions_42_43_44': '/'.join(map(str, predictions['fusion', 'clean'][:, i])),
                'noise_predictions_42_43_44': '/'.join(map(str, predictions['fusion', name][:, i])),
                'semantic_review': 'pending; automatically selected model-behavior example'})
    out.mkdir()
    save_csv(out/'verified_comparison.csv', comparison)
    save_csv(out/'clean_prediction_drift.csv', clean_drift)
    save_csv(out/'review_cases.csv', cases)
    make_plots(out, aggregate_rows, image)
    report = {'passed': True, 'prediction_sets': 66, 'rows_per_set': 699, 'derived_strings_checked': 11*699,
        'metrics_independently_recounted': True, 'probability_diagnostics_recounted': True,
        'aggregates_checked': 22, 'protocol_fingerprint': state['protocol_fingerprint'],
        'clean_feature_parity': state['clean_feature_parity'], 'clean_prediction_drift': clean_drift,
        'training_performed': False, 'test_scored': False,
        'source_manifest_sha256': sha256(run/'manifest.json'), 'image_control_manifest_sha256': sha256(control/'manifest.json'),
        'analysis_script_sha256': sha256(Path(__file__)),
        'bootstrap': {'replicates': 4000, 'seed': 20261104, 'pairing': 'same sampled IDs for every condition/model/seed',
            'scope': 'conditional on fixed checkpoints and one synthetic perturbation realization', 'multiple_comparisons_adjusted': False},
        'case_count': len(cases), 'team_semantic_review_completed': False}
    (out/'audit.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    for row in comparison:
        print(f"{row['model']:8s} {row['condition']:20s} F1={float(row['macro_f1_mean']):.6f}; drop={float(row['drop_macro_f1_mean']):+.6f}; flip={float(row['flip_rate_mean']):.4f}; drop CI=[{row['drop_macro_f1_paired_95ci_low']:+.6f}, {row['drop_macro_f1_paired_95ci_high']:+.6f}]")


def make_plots(out, rows, image):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    table = {(r['model'], r['condition']): r for r in rows}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey='row')
    for col, (op, levels) in enumerate([('char_delete', ['05', '10', '20']),
                                      ('char_substitute', ['05', '10', '20']), ('word_delete', ['10', '20', '30'])]):
        names = ['clean']+[f'{op}_{level}' for level in levels]
        xx = [0]+[int(level) for level in levels]
        for row_index, metric in enumerate(['macro_f1', 'f1_0']):
            ax = axes[row_index, col]
            for model, label, color in [('text_mlp', 'Text MLP', '#d97706'), ('fusion', 'Fusion MLP', '#1d4ed8')]:
                group = [table[model, name] for name in names]
                ax.errorbar(xx, [float(r[metric+'_mean']) for r in group],
                    yerr=[float(r[metric+'_std']) for r in group], marker='o', capsize=3, label=label, color=color)
            ax.axhline(float(image[metric+'_mean']), color='#64748b', linestyle='--', label='Image MLP (fixed clean input)')
            ax.set_ylim(0, 1)
            ax.set_xticks(xx)
            ax.grid(alpha=.2)
            ax.set_xlabel('Nominal corruption rate (%)')
            if row_index == 0:
                ax.set_title(op.replace('_', ' '))
            if col == 0:
                ax.set_ylabel('Macro-F1' if row_index == 0 else 'Class-0 F1')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9)
    fig.suptitle('Synthetic text noise; original image fixed; validation n=699\n3 saved seeds, mean +/- sample SD; proposed protocol')
    fig.tight_layout(rect=(0, .05, 1, .95))
    fig.savefig(out/'text_noise_curves.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric in zip(axes, ['macro_f1', 'f1_0']):
        for offset, model, color in [(-.18, 'text_mlp', '#d97706'), (.18, 'fusion', '#1d4ed8')]:
            group = [table[model, name] for name in ['clean', 'no_text']]
            ax.bar(np.arange(2)+offset, [float(r[metric+'_mean']) for r in group], width=.36,
                yerr=[float(r[metric+'_std']) for r in group], capsize=3, label=model, color=color)
        ax.axhline(float(image[metric+'_mean']), color='#64748b', linestyle='--', label='image MLP')
        ax.set_xticks([0, 1], ['Clean text', '[NO_TEXT]'])
        ax.set_ylim(0, 1)
        ax.set_ylabel(metric)
    axes[0].legend(fontsize=8)
    fig.suptitle('Missing-text diagnostic; original image retained; no retraining')
    fig.tight_layout()
    fig.savefig(out/'text_missing_diagnostic.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
