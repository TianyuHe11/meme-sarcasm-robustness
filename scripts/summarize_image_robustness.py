#!/usr/bin/env python3
"""Validate a full image robustness run and produce tables, plots and review cases.

Uses saved predictions only. Does not train, load models, or score a Test split.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ['macro_f1', 'accuracy', 'precision_0', 'recall_0', 'f1_0',
           'precision_1', 'recall_1', 'f1_1']
DROPS = ['macro_f1', 'f1_0', 'recall_0']
EXPECTED = {('clean', 0.0), ('gaussian_blur', 1.0), ('gaussian_blur', 2.0),
            ('gaussian_blur', 4.0), ('occlusion', .10), ('occlusion', .25),
            ('occlusion', .40), ('gray', 1.0)}
PRED_COLUMNS = {'sample_id', 'true_label', 'predicted_label', 'probability_1',
                'model_name', 'split', 'seed', 'condition', 'perturbation',
                'severity', 'perturbation_seed', 'protocol_version'}
CASE_COLUMNS = ['sample_id', 'seed', 'condition', 'perturbation', 'severity',
                'true_label', 'clean_predicted_label', 'perturbed_predicted_label',
                'clean_probability_1', 'perturbed_probability_1',
                'true_class_probability_drop', 'in_existing_review',
                'manual_explanation', 'embedded_text_damage_review']


def fail(message):
    raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip', dtype={'sample_id': str, 'donor_sample_id': str})


def constant(frame, column):
    values = frame[column].drop_duplicates()
    if len(values) != 1 or pd.isna(values.iloc[0]):
        fail(f'{column} must contain exactly one nonempty value')
    return values.iloc[0]


def check_protocol_identity(frame, manifest, path, require_version=False):
    if 'perturbation_seed' not in frame.columns:
        fail(f'{path}: missing perturbation_seed')
    if constant(frame, 'perturbation_seed') != manifest.get('perturbation_seed'):
        fail(f'{path}: perturbation seed differs from manifest')
    if require_version or 'protocol_version' in frame.columns:
        if 'protocol_version' not in frame.columns or str(constant(frame, 'protocol_version')) != manifest.get('protocol_version'):
            fail(f'{path}: protocol version differs from manifest')


def verify_declared_hashes(results, manifest):
    declared = manifest.get('output_sha256', {})
    if not isinstance(declared, dict):
        fail('manifest.output_sha256 must be a filename-to-SHA256 mapping')
    verified = {}
    for relative, expected in declared.items():
        candidate = Path(relative)
        if candidate.is_absolute() or '..' in candidate.parts:
            fail(f'Unsafe path in manifest.output_sha256: {relative}')
        relevant = relative.startswith(('predictions/', 'replacement/')) or relative in {
            'metrics.csv', 'donor_map.csv', 'replacement_diagnostics.csv', 'clean_reference_comparison.csv'}
        if not relevant:
            continue
        path = (results/candidate).resolve()
        if not path.is_relative_to(results.resolve()):
            fail(f'Hash target leaves the result directory: {relative}')
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdefABCDEF' for c in expected):
            fail(f'Invalid declared SHA256 for {relative}')
        actual = sha256(path)
        if actual != expected.lower():
            fail(f'{relative}: SHA256 differs from completed evaluator manifest')
        verified[relative] = actual
    return verified


def read_review_ids(path):
    review = pd.read_csv(path, dtype=str, encoding='utf-8-sig')
    matches = [name for name in ['sample_id', 'Sample ID', '样本编号'] if name in review.columns]
    if not matches:
        fail('Existing review CSV must contain sample_id, Sample ID, or 样本编号')
    columns = [review[name].dropna().str.strip() for name in matches]
    ids = {value for value in columns[0] if value}
    if any({value for value in values if value} != ids for values in columns[1:]):
        fail('Existing review CSV has conflicting sample ID columns')
    return ids


def binary_metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    a = int(((truth == 0) & (prediction == 0)).sum())
    b = int(((truth == 0) & (prediction == 1)).sum())
    c = int(((truth == 1) & (prediction == 0)).sum())
    d = int(((truth == 1) & (prediction == 1)).sum())
    safe = lambda numerator, denominator: numerator / denominator if denominator else 0.0
    f0, f1 = safe(2*a, 2*a+b+c), safe(2*d, 2*d+b+c)
    return dict(macro_f1=(f0+f1)/2, accuracy=(a+d)/(a+b+c+d),
                precision_0=safe(a, a+c), recall_0=safe(a, a+b), f1_0=f0,
                precision_1=safe(d, b+d), recall_1=safe(d, c+d), f1_1=f1,
                tn=a, fp=b, fn=c, tp=d)


def load_and_validate(results):
    manifest_path = results / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('completed') is not True:
        fail('Evaluation is incomplete. Wait for the evaluator to finish successfully.')
    if manifest.get('smoke') or manifest.get('n_rows') != 699:
        fail('This is a smoke/partial run. A report requires all 699 validation samples.')
    if sorted(manifest.get('seeds', [])) != [42, 43, 44]:
        fail('A full report requires exactly seeds 42, 43 and 44.')
    if not isinstance(manifest.get('protocol_version'), str) or not manifest['protocol_version']:
        fail('Manifest must identify protocol_version')
    if not isinstance(manifest.get('perturbation_seed'), int) or isinstance(manifest['perturbation_seed'], bool):
        fail('Manifest must identify an integer perturbation_seed')
    manifest['_verified_output_sha256'] = verify_declared_hashes(results, manifest)
    listed_conditions = manifest.get('conditions', [])
    if len(listed_conditions) != 8:
        fail('Expected eight conditions in the manifest.')
    expected_names = {c['name'] for c in listed_conditions}
    expected_keys = {(str(c['perturbation']), round(float(c['severity']), 12)) for c in listed_conditions}
    if len(expected_names) != 8 or expected_keys != EXPECTED:
        fail('Unexpected condition names or severities; verify the proposed protocol version.')
    ids = manifest.get('sample_id_order')
    if not isinstance(ids, list) or len(ids) != 699 or len(set(ids)) != 699:
        fail('Manifest must contain 699 unique validation sample IDs in sample_id_order.')
    source_hashes = {str(manifest_path.relative_to(results)): sha256(manifest_path)}
    frames, rows, global_labels = {}, [], None
    protocol = None
    perturbation_seed = None
    model_name = None
    for condition in listed_conditions:
        name = condition['name']
        for seed in [42, 43, 44]:
            path = results / 'predictions' / name / f'seed{seed}.csv'
            df = read_csv(path)
            missing = PRED_COLUMNS-set(df.columns)
            if missing:
                fail(f'{path}: missing columns {sorted(missing)}')
            check_protocol_identity(df, manifest, path, require_version=True)
            if len(df) != 699 or df.sample_id.isna().any() or not df.sample_id.is_unique:
                fail(f'{path}: expected 699 unique, nonempty sample IDs')
            if df.sample_id.tolist() != ids:
                fail(f'{path}: sample ID order differs from the manifest')
            if constant(df, 'seed') != seed or constant(df, 'split') != 'validation':
                fail(f'{path}: seed/split mismatch')
            if constant(df, 'condition') != name or constant(df, 'perturbation') != condition['perturbation']:
                fail(f'{path}: condition mismatch')
            if not np.isclose(float(constant(df, 'severity')), float(condition['severity']), atol=1e-12, rtol=0):
                fail(f'{path}: severity mismatch')
            current_protocol = str(constant(df, 'protocol_version'))
            current_perturbation_seed = int(constant(df, 'perturbation_seed'))
            current_model = str(constant(df, 'model_name'))
            if protocol is None:
                protocol, perturbation_seed, model_name = current_protocol, current_perturbation_seed, current_model
            if (current_protocol, current_perturbation_seed, current_model) != (protocol, perturbation_seed, model_name):
                fail(f'{path}: protocol, perturbation seed or model identity changed')
            probability = df.probability_1.to_numpy(dtype=float)
            if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                fail(f'{path}: probabilities must be finite and between zero and one')
            if not set(df.true_label).issubset({0, 1}) or not set(df.predicted_label).issubset({0, 1}):
                fail(f'{path}: labels must be 0/1')
            if not np.array_equal((probability >= .5).astype(int), df.predicted_label.to_numpy()):
                fail(f'{path}: predictions do not use threshold 0.5')
            if global_labels is None:
                global_labels = df.true_label.to_numpy()
            elif not np.array_equal(global_labels, df.true_label.to_numpy()):
                fail(f'{path}: true labels differ across conditions or training seeds')
            measured = binary_metrics(df.true_label, df.predicted_label)
            rows.append(dict(seed=seed, condition=name, perturbation=condition['perturbation'],
                             severity=float(condition['severity']), perturbation_seed=perturbation_seed,
                             protocol_version=protocol, n=699, **measured))
            frames[(seed, name)] = df
            source_hashes[str(path.relative_to(results))] = sha256(path)
    measured = pd.DataFrame(rows)
    clean = measured[measured.perturbation == 'clean'].set_index('seed')
    for key in DROPS:
        measured['drop_'+key] = [float(clean.loc[row.seed, key])-getattr(row, key)
                                 for row in measured.itertuples()]
    saved_path = results/'metrics.csv'
    saved = read_csv(saved_path)
    check_protocol_identity(saved, manifest, saved_path, require_version=True)
    if len(saved) != 24 or saved.duplicated(['seed', 'condition']).any():
        fail('metrics.csv must contain exactly 24 unique seed/condition rows')
    saved = saved.set_index(['seed', 'condition'])
    for row in measured.to_dict('records'):
        key = (row['seed'], row['condition'])
        if key not in saved.index:
            fail(f'metrics.csv is missing {key}')
        for metric in METRICS + ['tn', 'fp', 'fn', 'tp'] + ['drop_'+m for m in DROPS]:
            if metric not in saved.columns or not np.isclose(float(saved.loc[key, metric]), row[metric], atol=1e-6, rtol=0):
                fail(f'metrics.csv disagrees with predictions for {key}: {metric}')
        if int(saved.loc[key, 'n']) != 699:
            fail(f'metrics.csv has a non-699 row count for {key}')
    source_hashes['metrics.csv'] = sha256(saved_path)
    return manifest, measured, frames, source_hashes


def aggregate_metrics(measured, conditions):
    result = []
    for condition in conditions:
        group = measured[measured.condition == condition['name']]
        if set(group.seed) != {42, 43, 44} or len(group) != 3:
            fail(f'Incomplete seeds for {condition["name"]}')
        row = dict(condition=condition['name'], perturbation=condition['perturbation'],
                   severity=float(condition['severity']), n_samples=699, n_seeds=3,
                   perturbation_seed=int(group.perturbation_seed.iloc[0]),
                   protocol_version=group.protocol_version.iloc[0])
        for metric in METRICS + ['drop_'+m for m in DROPS]:
            row[metric+'_mean'] = float(group[metric].mean())
            row[metric+'_std'] = float(group[metric].std(ddof=1))
        result.append(row)
    return pd.DataFrame(result)


def collect_failures(frames, conditions, cases_per_group, reviewed_ids):
    clean_name = next(c['name'] for c in conditions if c['perturbation'] == 'clean')
    rows = []
    for condition in conditions:
        if condition['perturbation'] == 'clean':
            continue
        for seed in [42, 43, 44]:
            clean, current = frames[(seed, clean_name)], frames[(seed, condition['name'])]
            selected = ((clean.true_label == clean.predicted_label) &
                        (current.true_label != current.predicted_label))
            candidates = []
            for index in np.flatnonzero(selected.to_numpy()):
                a, b = clean.iloc[index], current.iloc[index]
                pclean, pcurrent = float(a.probability_1), float(b.probability_1)
                true_drop = pclean-pcurrent if int(a.true_label) == 1 else pcurrent-pclean
                candidates.append(dict(sample_id=a.sample_id, seed=seed, condition=condition['name'],
                    perturbation=condition['perturbation'], severity=condition['severity'],
                    true_label=int(a.true_label), clean_predicted_label=int(a.predicted_label),
                    perturbed_predicted_label=int(b.predicted_label), clean_probability_1=pclean,
                    perturbed_probability_1=pcurrent, true_class_probability_drop=true_drop,
                    in_existing_review=(a.sample_id in reviewed_ids) if reviewed_ids is not None else '',
                    manual_explanation='', embedded_text_damage_review='pending human inspection'))
            candidates.sort(key=lambda r: (r['true_label'], -r['true_class_probability_drop'], r['sample_id']))
            rows.extend(candidates[:cases_per_group])
    return pd.DataFrame(rows, columns=CASE_COLUMNS)


def replacement_summary(results, ids, frames, clean_name, manifest=None):
    path = results/'replacement_diagnostics.csv'
    if not path.exists():
        return None, {}
    df = read_csv(path)
    if manifest is None:
        manifest = json.loads((results/'manifest.json').read_text(encoding='utf-8'))
    check_protocol_identity(df, manifest, path)
    required = {'seed', 'n', 'flip_rate', 'mean_absolute_probability_change', 'mean_signed_probability_change',
                'perturbation_seed', 'diagnostic_only'}
    if not required.issubset(df.columns) or len(df) != 3 or set(df.seed) != {42, 43, 44}:
        fail('Replacement diagnostics must contain all three training seeds')
    if any('f1' in c.lower() or 'accuracy' in c.lower() for c in df.columns):
        fail('Replacement diagnostics must not report accuracy or F1 against original labels')
    if not (df.n == 699).all() or not df.diagnostic_only.astype(str).str.lower().isin(['true', '1']).all():
        fail('Replacement diagnostics must be marked diagnostic_only with 699 rows')
    for metric in ['flip_rate', 'mean_absolute_probability_change', 'mean_signed_probability_change']:
        values = df[metric].to_numpy(dtype=float)
        low = -1 if metric == 'mean_signed_probability_change' else 0
        if not np.isfinite(values).all() or ((values < low) | (values > 1)).any():
            fail(f'Invalid replacement diagnostic {metric}')
    donors = read_csv(results/'donor_map.csv')
    check_protocol_identity(donors, manifest, results/'donor_map.csv')
    if donors.sample_id.tolist() != ids or set(donors.donor_sample_id) != set(ids):
        fail('Replacement donor map must be a permutation of the same 699 validation IDs')
    if len(donors) != 699 or (donors.sample_id == donors.donor_sample_id).any():
        fail('Replacement donor map must not contain self-replacements')
    hashes={'replacement_diagnostics.csv':sha256(path), 'donor_map.csv':sha256(results/'donor_map.csv')}
    for seed in [42,43,44]:
        prediction_path=results/'replacement'/f'seed{seed}.csv'
        current=read_csv(prediction_path)
        required_prediction={'sample_id','donor_sample_id','clean_predicted_label','replacement_predicted_label',
            'clean_probability_1','replacement_probability_1','flipped','probability_change',
            'abs_probability_change','model_name','seed','perturbation_seed','diagnostic_only'}
        if not required_prediction.issubset(current.columns) or len(current)!=699:
            fail(f'{prediction_path}: missing diagnostic columns or samples')
        check_protocol_identity(current, manifest, prediction_path)
        if 'true_label' in current.columns or any('f1' in c.lower() or 'accuracy' in c.lower() for c in current.columns):
            fail(f'{prediction_path}: replacement diagnostic must not attach original-label scores')
        if current.sample_id.tolist()!=ids or current.donor_sample_id.tolist()!=donors.donor_sample_id.tolist():
            fail(f'{prediction_path}: donor mapping differs')
        if constant(current,'seed')!=seed or not current.diagnostic_only.astype(str).str.lower().isin(['true','1']).all():
            fail(f'{prediction_path}: seed or diagnostic-only flag mismatch')
        a=current.clean_probability_1.to_numpy(dtype=float)
        b=current.replacement_probability_1.to_numpy(dtype=float)
        if not np.isfinite(a).all() or not np.isfinite(b).all() or ((a<0)|(a>1)|(b<0)|(b>1)).any():
            fail(f'{prediction_path}: invalid probabilities')
        clean=frames[(seed,clean_name)]
        if not np.allclose(a,clean.probability_1,atol=1e-12,rtol=0):
            fail(f'{prediction_path}: clean probabilities disagree with clean evaluation')
        if not np.array_equal(current.clean_predicted_label,(a>=.5).astype(int)) or not np.array_equal(current.replacement_predicted_label,(b>=.5).astype(int)):
            fail(f'{prediction_path}: prediction threshold mismatch')
        flipped=((a>=.5)!=(b>=.5))
        recorded_flip=current.flipped.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
        if recorded_flip.isna().any() or not np.array_equal(recorded_flip.to_numpy(dtype=bool),flipped):
            fail(f'{prediction_path}: flipped flags disagree with predictions')
        if not np.allclose(current.probability_change,b-a,atol=1e-12,rtol=0) or not np.allclose(current.abs_probability_change,np.abs(b-a),atol=1e-12,rtol=0):
            fail(f'{prediction_path}: probability changes disagree with saved probabilities')
        record=df[df.seed==seed].iloc[0]
        if constant(current,'perturbation_seed')!=record.perturbation_seed:
            fail(f'{prediction_path}: perturbation seed mismatch')
        for key,value in {'flip_rate':float(flipped.mean()),
            'mean_absolute_probability_change':float(np.abs(b-a).mean()),
            'mean_signed_probability_change':float((b-a).mean())}.items():
            if not np.isclose(float(record[key]),value,atol=1e-6,rtol=0):
                fail(f'{prediction_path}: summary {key} disagrees with predictions')
        hashes[str(prediction_path.relative_to(results))]=sha256(prediction_path)
    result = {}
    for metric in ['flip_rate', 'mean_absolute_probability_change', 'mean_signed_probability_change']:
        result[metric+'_mean'] = float(df[metric].mean())
        result[metric+'_std'] = float(df[metric].std(ddof=1))
    return result, hashes


def plots(aggregate, out):
    os.environ.setdefault('MPLCONFIGDIR', str(out/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'figure.dpi':150, 'savefig.dpi':180})
    clean = aggregate[aggregate.perturbation == 'clean'].iloc[0]
    made = []
    for perturbation, xlabel, filename in [
        ('gaussian_blur', 'Gaussian sigma (pixels at 224 x 224)', 'gaussian_blur_curves.png'),
        ('occlusion', 'Target occluded image area (%)', 'occlusion_curves.png')]:
        part = aggregate[aggregate.perturbation == perturbation].sort_values('severity')
        x = [0.] + part.severity.tolist()
        if perturbation == 'occlusion':
            x = [100*v for v in x]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
        for ax, metric, title in zip(axes, ['macro_f1','f1_0','recall_0'], ['Macro F1', 'Class 0 F1', 'Class 0 recall']):
            y = [float(clean[metric+'_mean'])] + part[metric+'_mean'].tolist()
            error = [float(clean[metric+'_std'])] + part[metric+'_std'].tolist()
            ax.errorbar(x, y, yerr=error, marker='o', capsize=4, linewidth=1.8, color='#1d5f8a')
            ax.set(xlabel=xlabel, ylabel=title, title=title, ylim=(0,1), xticks=x)
            ax.grid(axis='y', alpha=.18)
        fig.suptitle('Image linear head | seeds 42, 43, 44 | mean +/- sample SD', fontsize=12)
        fig.savefig(out/filename)
        plt.close(fig)
        made.append(filename)
    gray = aggregate[aggregate.perturbation == 'gray'].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), constrained_layout=True)
    for ax, metric, title in zip(axes, ['macro_f1','f1_0','recall_0'], ['Macro F1', 'Class 0 F1', 'Class 0 recall']):
        ax.bar(['Clean', 'Gray RGB 128'], [clean[metric+'_mean'], gray[metric+'_mean']],
               yerr=[clean[metric+'_std'], gray[metric+'_std']], capsize=4, color=['#1d5f8a','#929da5'])
        ax.set(title=title, ylim=(0,1))
        ax.grid(axis='y', alpha=.18)
    fig.suptitle('Gray input is an image-missing proxy; it is not a zero-feature intervention.', fontsize=11)
    fig.savefig(out/'gray_comparison.png')
    plt.close(fig)
    made.append('gray_comparison.png')
    return made


def html_report(out, manifest, aggregate, replacement, cases, figures):
    esc = lambda v: html.escape(str(v), quote=True)
    display = pd.DataFrame({
        '条件':aggregate.condition,
        'Macro F1 均值 ± SD':[f'{m:.4f} ± {s:.4f}' for m,s in zip(aggregate.macro_f1_mean,aggregate.macro_f1_std)],
        'Macro F1 下降量 ± SD':[f'{m:.4f} ± {s:.4f}' for m,s in zip(aggregate.drop_macro_f1_mean,aggregate.drop_macro_f1_std)],
        'Class 0 F1 均值 ± SD':[f'{m:.4f} ± {s:.4f}' for m,s in zip(aggregate.f1_0_mean,aggregate.f1_0_std)],
        'Class 0 recall 均值 ± SD':[f'{m:.4f} ± {s:.4f}' for m,s in zip(aggregate.recall_0_mean,aggregate.recall_0_std)],
    })
    protocol_status = manifest.get('protocol_status', 'unknown')
    replacement_html = '<p>本次输出未包含替换图片诊断。</p>'
    if replacement:
        replacement_html = '<p>这里只报告相对 clean 的预测翻转和概率变化，未把原标签下的准确率或 F1 当作替换图片的结论。</p>'
        replacement_html += '<table><thead><tr><th>诊断项</th><th>三个种子均值 ± SD</th></tr></thead><tbody>'
        for key,label in [('flip_rate','预测翻转率'),('mean_absolute_probability_change','平均绝对概率变化'),
                          ('mean_signed_probability_change','平均有符号概率变化')]:
            replacement_html += f'<tr><td>{label}</td><td>{replacement[key+"_mean"]:.4f} ± {replacement[key+"_std"]:.4f}</td></tr>'
        replacement_html += '</tbody></table>'
    provenance = {k:manifest[k] for k in ['protocol_version','protocol_status','protocol_fingerprint','device','n_rows',
                 'seeds','perturbation_seed','commit','encoder_model_id','encoder_revision_requested',
                 'encoder_commit_resolved','processor_class','processor_fingerprint','precision'] if k in manifest}
    quality_flags = manifest.get('quality_flags', [])
    if quality_flags:
        quality_html = '<h2>解释结果前需核查的问题</h2><p><strong>评估器记录了以下质量标记。请先排查 clean 基线差异，再解释扰动效果或用于跨模型比较。</strong></p><ul>'
        quality_html += ''.join('<li>'+esc(flag)+'</li>' for flag in quality_flags)+'</ul>'
    else:
        quality_html = '<p>评估器未记录质量标记；这不替代团队参数确认和人工案例检查。</p>'
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>图片基线鲁棒性结果</title><style>
body{{font:16px/1.65 system-ui,-apple-system,sans-serif;color:#18232c;background:#fff;margin:0}}main{{max-width:1100px;margin:40px auto;padding:0 24px 64px}}h1{{font-size:30px}}h2{{margin-top:34px;font-size:21px}}p{{max-width:900px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border:1px solid #d6dde2;padding:9px 12px;text-align:left}}th{{background:#edf2f5}}tbody tr:nth-child(even){{background:#fafbfd}}img{{width:100%;height:auto;margin:16px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}}a{{color:#175c8a}}.muted{{color:#52616b}}
</style><main><h1>图片基线鲁棒性结果</h1>
<p>冻结 CLIP 加线性头；三个训练种子 42、43、44；每个条件均使用相同的 699 条验证样本。指标由保存的逐样本预测重新计算，并与原指标表核对。</p>
<p><strong>参数状态：{esc(protocol_status)}。</strong> 本报告仅含图片模型。与多模态模型的正式比较，仍需要另一组使用完全相同的样本、处理阶段、强度和扰动随机种子运行。</p>
{quality_html}
<h2>结果表</h2><p>SD 为三个训练种子的样本标准差（ddof=1）。下降量逐种子计算为 clean 减扰动结果，再汇总均值与 SD；负值表示该指标提高。训练种子的变化不能代表扰动位置随机性的全部不确定性。</p>
{display.to_html(index=False, escape=True, border=0)}
<p><a href="aggregate.csv">完整均值与标准差表</a> · <a href="metrics_recomputed.csv">逐种子指标</a></p>
<h2>曲线</h2>{''.join('<img src="'+esc(f)+'" alt="'+esc(f)+'">' for f in figures)}
<h2>替换图片诊断</h2>{replacement_html}
<h2>需要人工检查的失败案例</h2><p>已导出 {len(cases)} 条 clean 预测正确、扰动后预测错误的候选记录，优先保留 class 0，并按真实类别概率下降排序。它们是人工复核候选，不能仅凭概率变化判断失败原因。</p>
<p><a href="failure_cases.csv">下载候选案例表</a>。请结合原有32例检查补充解释，记录嵌入文字是否变得模糊或被遮住。模糊与遮挡同时影响图片中的文字和其他视觉内容，不能直接据此声称模型只依赖背景。</p>
<h2>运行信息</h2><pre>{esc(json.dumps(provenance,ensure_ascii=False,indent=2))}</pre>
<p class="muted">本报告未训练模型、未评估 Test，也没有生成或推测多模态成绩。完整源文件哈希与校验范围见 report_manifest.json。</p></main></html>'''
    (out/'report.html').write_text(body,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir',type=Path)
    parser.add_argument('--out',type=Path,default=None,help='New directory; defaults to RESULTS/report')
    parser.add_argument('--cases-per-group',type=int,default=8,help='Maximum cases per seed/perturbation condition')
    parser.add_argument('--existing-review',type=Path,default=None,help='Existing review CSV with sample_id, Sample ID, or 样本编号 column')
    args=parser.parse_args()
    if args.cases_per_group < 1:
        parser.error('--cases-per-group must be positive')
    results=args.results_dir.resolve()
    out=args.out.resolve() if args.out else results/'report'
    if out.exists():
        fail(f'Output already exists: {out}. Choose a new --out directory.')
    manifest, measured, frames, source_hashes=load_and_validate(results)
    reviewed_ids=None
    if args.existing_review:
        reviewed_ids=read_review_ids(args.existing_review)
        source_hashes[str(args.existing_review.resolve())]=sha256(args.existing_review)
    aggregate=aggregate_metrics(measured,manifest['conditions'])
    cases=collect_failures(frames,manifest['conditions'],args.cases_per_group,reviewed_ids)
    clean_name=next(c['name'] for c in manifest['conditions'] if c['perturbation']=='clean')
    replacement,replacement_hashes=replacement_summary(results,manifest['sample_id_order'],frames,clean_name,manifest)
    source_hashes.update(replacement_hashes)
    out.mkdir(parents=True,exist_ok=False)
    report_meta=dict(completed=False,source_directory=str(results),source_hashes=source_hashes,
        protocol_status=manifest.get('protocol_status','unknown'),n_samples=699,seeds=[42,43,44],
        n_conditions=8,standard_deviation='sample SD, ddof=1',
        quality_flags=manifest.get('quality_flags',[]),
        interpretation_status='investigate_quality_flags' if manifest.get('quality_flags') else 'no_evaluator_quality_flags',
        verified_evaluator_output_sha256=manifest.get('_verified_output_sha256',{}),
        paired_drop_definition='Within each seed: fresh clean minus perturbed metric; then mean/sample SD across seeds.',
        scope='Image linear-head validation results only. No multimodal comparison is implied.')
    dump_json(out/'report_manifest.json',report_meta)
    measured.to_csv(out/'metrics_recomputed.csv',index=False,encoding='utf-8-sig')
    aggregate.to_csv(out/'aggregate.csv',index=False,encoding='utf-8-sig')
    cases.to_csv(out/'failure_cases.csv',index=False,encoding='utf-8-sig')
    if replacement:
        dump_json(out/'replacement_summary.json',replacement)
    figures=plots(aggregate,out)
    html_report(out,manifest,aggregate,replacement,cases,figures)
    report_meta.update(completed=True,output_sha256={p.name:sha256(p) for p in out.iterdir()
                        if p.is_file() and p.name!='report_manifest.json'})
    dump_json(out/'report_manifest.json',report_meta)
    print('REPORT OK: verified 24 prediction files, 699 samples each; three-seed sample SD.')
    print(f'Open: {out/"report.html"}')


if __name__=='__main__':
    main()
