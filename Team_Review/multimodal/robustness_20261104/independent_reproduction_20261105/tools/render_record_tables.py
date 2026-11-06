"""Render Markdown tables for the reproduction record from the comparison CSVs (no hand-typed numbers).

Usage: python -I -X utf8 render_record_tables.py --checks <compare_with_reference out dir>
          --new <full out dir> --out <markdown file (must not exist)> --per-seed-out <markdown file>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

MODEL_LABEL = {('visual_fusion', 'fusion'): '融合 MLP（视觉扰动）', ('image_mlp_control', 'image_mlp'): '图片 MLP 对照',
               ('text_noise', 'text_mlp'): '文本 MLP（文本扰动）', ('text_noise', 'fusion'): '融合 MLP（文本扰动）'}


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def f(x, digits=4):
    return f'{float(x):.{digits}f}'


def sci(x):
    x = float(x)
    return '0' if x == 0 else f'{x:.1e}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checks', type=Path, required=True)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-seed-out', type=Path, required=True)
    args = parser.parse_args()
    checks, new = args.checks.resolve(), args.new.resolve()
    lines = []

    # A. clean reference checks for all nine saved heads
    lines += ['### A. clean 与历史分数（容差 0.01 Macro-F1）', '',
              '| 实验 | 模型 | seed | 历史 clean Macro-F1 | 本次 clean Macro-F1 | 绝对差 | 状态 |', '|---|---|---|---|---|---|---|']
    for r in read_csv(new / 'visual/validation/clean_reference_comparison.csv'):
        lines.append(f"| 视觉 | 融合 MLP | {r['seed']} | {f(r['historical_clean_macro_f1'], 6)} | {f(r['shared_clean_macro_f1'], 6)} | {sci(r['absolute_difference'])} | {r['status']} |")
    for r in read_csv(new / 'image_mlp/validation/clean_reference_comparison.csv'):
        lines.append(f"| 视觉 | 图片 MLP | {r['seed']} | {f(r['reference'], 6)} | {f(r['fresh'], 6)} | {sci(r['absolute_difference'])} | {r['status']} |")
    for r in read_csv(new / 'text/validation/clean_reference_comparison.csv'):
        label = '文本 MLP' if r['model'] == 'text_mlp' else '融合 MLP'
        lines.append(f"| 文本 | {label} | {r['seed']} | {f(r['reference'], 6)} | {f(r['fresh'], 6)} | {sci(r['absolute_difference'])} | {r['status']} |")
    lines.append('')

    # B. aggregate table (three-seed mean / sample SD) with max difference vs reference
    agg = read_csv(checks / '07_aggregate_mean_sd_comparison.csv')
    metric_rows = read_csv(checks / '05_metrics_by_model_condition_seed.csv')
    flips = {}
    for r in metric_rows:
        if 'flip_rate_new' in r and r['flip_rate_new'] != '':
            flips.setdefault((r['experiment'], r['model'], r['condition']), []).append(float(r['flip_rate_new']))
    lines += ['### B. 各条件三 seed 均值 ± 样本 SD（ddof=1），本次 full 结果', '',
              '“与参考最大差”取该行 8 个指标的均值和 SD 与参考 aggregate.csv 的最大绝对差。', '',
              '| 模型 | 条件 | Macro-F1 | Accuracy | F1_0 | Recall_0 | Precision_0 | F1_1 | 预测翻转率 | 与参考最大差 |',
              '|---|---|---|---|---|---|---|---|---|---|']
    metrics = ('macro_f1', 'accuracy', 'precision_0', 'recall_0', 'f1_0', 'precision_1', 'recall_1', 'f1_1')
    for r in agg:
        key = (r['experiment'], r['model'])
        diff = max(max(abs(float(r[f'{m}_mean_diff'])), abs(float(r[f'{m}_std_diff']))) for m in metrics)
        flip = flips.get((r['experiment'], r['model'], r['condition']))
        flip_text = f'{sum(flip) / len(flip):.1%}' if flip else '—'
        lines.append(f"| {MODEL_LABEL[key]} | {r['condition']} | {f(r['macro_f1_mean_new'])} ± {f(r['macro_f1_std_new'])} | "
                     f"{f(r['accuracy_mean_new'])} | {f(r['f1_0_mean_new'])} ± {f(r['f1_0_std_new'])} | {f(r['recall_0_mean_new'])} | "
                     f"{f(r['precision_0_mean_new'])} | {f(r['f1_1_mean_new'])} | {flip_text} | {sci(diff)} |")
    lines.append('')

    # C. prediction-level parity per experiment
    groups = read_csv(checks / '02_prediction_groups_comparison.csv')
    lines += ['### C. 逐样本预测与参考的一致性', '',
              '| 实验 | 预测组 | 行数 | 文件逐字节一致 | 预测标签不一致 | 概率完全相等的行 | 最大 \\|Δp\\| | ID/顺序 | 标签 | p≥0.5 规则 |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for experiment, label in [('visual_fusion', '融合 MLP × 8 视觉条件'), ('visual_fusion_extended', '（融合扩展列文件）'),
                              ('image_mlp_control', '图片 MLP × 8 视觉条件'), ('text_noise', '文本 MLP + 融合 × 11 文本条件')]:
        subset = [g for g in groups if g['experiment'] == experiment]
        rows = sum(int(g['n_new']) for g in subset)
        lines.append(f"| {label} | {len(subset)} | {rows} | {sum(g['bytes_identical'] == 'True' for g in subset)}/{len(subset)} | "
                     f"{sum(int(g['label_disagreements']) for g in subset)} | {sum(int(g['prob_exact_equal_rows']) for g in subset)}/{rows} | "
                     f"{sci(max(float(g['prob_max_abs_diff']) for g in subset))} | "
                     f"{'一致' if all(g['ids_order_match_dataset_new'] == 'True' and g['ids_order_match_dataset_ref'] == 'True' for g in subset) else '不一致'} | "
                     f"{'一致' if all(g['labels_match_dataset_new'] == 'True' for g in subset) else '不一致'} | "
                     f"{'全部满足' if all(g['threshold_0p5_rule_new'] == 'True' and g['threshold_0p5_rule_ref'] == 'True' for g in subset) else '有违反'} |")
    lines.append('')

    # D. text inputs
    text = read_csv(checks / '10_text_derived_strings_and_features.csv')
    changes = {r['condition']: r for r in read_csv(new / 'text/validation/effective_text_changes.csv')}
    lines += ['### D. 文本扰动：派生字符串与新提取的 DistilBERT 特征', '',
              '| 条件 | 派生文本与参考逐字节一致 | 实际改变文本数 | token 输入改变数 | 实际加权比例 | 特征张量完全相等 | 特征最大 \\|Δ\\| |',
              '|---|---|---|---|---|---|---|']
    for r in text:
        c = changes[r['condition']]
        lines.append(f"| {r['condition']} | {'是' if r['jsonl_bytes_identical'] == 'True' else '否'} | {c['text_changed']}/{c['n']} | "
                     f"{c['token_input_changed']}/{c['n']} | {float(c['realized_rate_weighted']):.4f} | "
                     f"{'是' if r['feature_tensor_equal'] == 'True' else '否'} | {sci(r['feature_max_abs_diff'])} |")
    lines.append('')
    args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')

    # E. per-seed template table (all 114 rows)
    template = read_csv(checks / '12_review_template_table_all_114.csv')
    per_seed = ['# 逐 seed 验证结果（114 组，本次 full；与参考差值为 8 个指标的最大绝对差）', '',
                '| model | seed | condition | Macro-F1 | Accuracy | F1_0 | Recall_0 | Precision_0 | F1_1 | TN/FP/FN/TP | 与参考差值 |',
                '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in template:
        label = MODEL_LABEL[(r['experiment'], r['model'])]
        per_seed.append(f"| {label} | {r['seed']} | {r['condition']} | {f(r['macro_f1'], 6)} | {f(r['accuracy'], 6)} | {f(r['f1_0'], 6)} | "
                        f"{f(r['recall_0'], 6)} | {f(r['precision_0'], 6)} | {f(r['f1_1'], 6)} | {r['tn']}/{r['fp']}/{r['fn']}/{r['tp']} | "
                        f"{sci(r['max_abs_diff_vs_reference_all_metrics'])} |")
    args.per_seed_out.write_text('\n'.join(per_seed) + '\n', encoding='utf-8', newline='\n')
    print(args.out.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
