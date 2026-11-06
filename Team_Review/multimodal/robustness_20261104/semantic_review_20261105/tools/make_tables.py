"""Write the Chinese per-sample table and the 13-case core table from the final English records (read-only on inputs).

语义复核样本表.csv mirrors semantic_review_samples.csv with Chinese headers and values (UTF-8 with BOM, like
Team_Review/image/manual_review/Manual_Review_Chinese.csv). core_cases_13.csv puts, per core case, the original report's
observation (quoted verbatim from repo/docs), the AI adjudicator's verdict, the main-session verdict and the final verdict
(draft/core_final_verdicts.json, written after comparing the two; falls back to the main-session verdict).
Usage: python -I -X utf8 make_tables.py --final <analysis/final> --handoff <handoff top> --draft <semantic_review/draft>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

VALUE_ZH = {
    'exact': '一致', 'minor_errors': '轻微错误', 'major_errors': '严重错误', 'no_text_in_image': '图中无文字',
    'text_input_empty': '文本为空', 'all': '全部', 'part': '部分', 'none': '无', 'yes': '是', 'partial': '部分',
    'partly': '部分', 'no': '否', 'not_applicable': '不适用', 'unclear': '不确定', 'easy': '容易', 'effortful': '费力',
    'hard': '困难', 'mild': '轻微', 'strong': '强烈', 'sarcastic': '讽刺', 'not_sarcastic': '非讽刺', 'ambiguous': '模棱两可',
    'consistent_clear': '一致（清楚）', 'consistent_boundary': '一致（处于边界）', 'contestable': '可争议',
    'inconsistent_with_definition': '与严格定义不符', 'agree': '同意', 'partially_agree': '部分同意', 'disagree': '不同意',
    'not_core': '', 'adjudicated': '揭盲裁决', 'blind_agreement': '盲审一致（未裁决）', 'pending': '待人工确认',
    'True': '是', 'False': '否',
}
LIST_ZH = {
    'humor_vs_sarcasm': '幽默与讽刺', 'mocking_without_irony': '嘲讽但无反语', 'criticism_or_hypocrisy_vs_sarcasm': '批评/双标与讽刺',
    'offensive_or_insult_vs_sarcasm': '冒犯/辱骂与讽刺', 'wholesome_or_motivational': '温情/励志', 'needs_background_knowledge': '需要背景知识',
    'ocr_or_attached_text': 'OCR/附文', 'depends_on_image': '依赖图片', 'none': '无', 'main_text': '主要文字', 'some_text': '部分文字',
    'face_or_person': '人脸/人物', 'key_object': '关键物体', 'background_only': '仅背景',
    'core_case': '核心案例', 'base_class0': '随机基线-0类', 'base_class1': '随机基线-1类',
    'pop:V_clean_fusion_helps': '视觉-clean 融合帮助', 'pop:V_clean_fusion_hurts': '视觉-clean 融合损害',
    'pop:V_occ25_rescue': '视觉-遮挡25%纠正', 'pop:V_gray_class0_loss': '视觉-灰图丢失0类',
    'pop:T_cs20_breaks': '文本-替换20%由对变错', 'pop:T_cs20_corrects': '文本-替换20%由错变对',
    'pop:T_wd30_breaks': '文本-删词30%由对变错', 'pop:T_wd30_corrects': '文本-删词30%由错变对',
    'pop:T_notext_breaks': '文本-缺失文本由对变错', 'pop:T_notext_corrects': '文本-缺失文本由错变对',
}
TARGET_ZH = {'none': '无', 'specific_person': '特定人物', 'group_of_people': '群体', 'behavior_or_situation': '行为或情境',
             'self': '自嘲', 'media_product_or_franchise': '作品/产品/系列', 'other': '其他'}
COLUMNS = [
    ('sample_id', '样本编号'), ('strata', '复核分层'), ('core_case_roles', '核心案例角色'), ('label_binary', '数据集标签（1=讽刺）'),
    ('label_sarcasm_4level', '数据集讽刺等级'), ('label_humor', '数据集幽默等级'), ('label_offensive', '数据集冒犯等级'),
    ('fusion_visualrun_clean_pred', '融合 clean 预测（seed 42/43/44）'), ('image_mlp_clean_pred', '图片 MLP clean 预测'),
    ('text_mlp_clean_pred', '文本 MLP clean 预测'), ('fusion_visualrun_occlusion_25_pred', '融合 遮挡25% 预测'),
    ('fusion_visualrun_gray_pred', '融合 灰图 预测'), ('fusion_textrun_char_substitute_20_pred', '融合 替换20% 预测'),
    ('fusion_textrun_word_delete_30_pred', '融合 删词30% 预测'), ('fusion_textrun_no_text_pred', '融合 缺失文本 预测'),
    ('blind_votes', '盲审票 A/B/C（1=讽刺）'), ('blind_3way', '盲审三分类 A/B/C'), ('blind_confidence', '盲审把握 A/B/C（1-5）'),
    ('final_sarcasm', '最终判断（严格定义，1=讽刺）'), ('final_sarcasm_3way', '最终三分类'), ('mocking_or_ridicule', '是否嘲弄/挖苦'),
    ('mocking_target', '嘲弄对象'), ('humor_present', '是否幽默'), ('label_assessment', '标签评估（不改标签）'),
    ('boundary_types', '边界类型'), ('ocr_fidelity', '文本与图中文字一致性'), ('extra_text_not_in_image', '文本中有、图中没有的附文'),
    ('watermark_or_ui_text', '图中可见的水印/界面文字'), ('missing_visible_text', '图中有而文本缺失'),
    ('key_text_in_crop', '关键文字在 224 中心裁剪内'), ('crop_text_legible', '224 分辨率下可读'),
    ('text_alone_sufficient', '仅文本能否理解'), ('image_alone_sufficient', '仅图片能否理解'), ('picture_content_needed', '是否需要画面内容'),
    ('occ25_covers', '遮挡25%遮住'), ('occ25_key_cue_removed', '遮挡25%是否去掉关键线索'), ('cs20_readability', '替换20%后可读性'),
    ('cs20_meaning_preserved', '替换20%后含义保留'), ('wd30_meaning_preserved', '删词30%后含义保留'), ('offensive_level', '冒犯程度'),
    ('meme_meaning_A', '梗图含义（标注员A，英文）'), ('comment_zh', '语义意见（裁决）'), ('core_verdict', '对原报告观察的判定（AI 裁决）'),
    ('core_comment_zh', '对原报告观察的意见（AI 裁决）'), ('source', '结果来源'), ('human_confirmation', '人工确认'),
]


def zh_value(column, value):
    if column in ('label_binary', 'label_sarcasm_4level', 'label_humor', 'label_offensive'):
        return value  # dataset label values stay verbatim (not_sarcastic/general/..., not_funny/...)
    if value.startswith('split:'):  # blind rounds disagreed on a field that was not adjudicated
        table = TARGET_ZH if column == 'mocking_target' else VALUE_ZH
        return '分歧：' + '/'.join(table.get(v, v) for v in value[len('split:'):].split('|'))
    if column in ('strata', 'boundary_types', 'occ25_covers', 'core_case_roles'):
        return '；'.join(LIST_ZH.get(v, v) for v in value.split(';') if v)
    if column == 'mocking_target':
        return TARGET_ZH.get(value, value)
    if column in ('extra_text_not_in_image', 'watermark_or_ui_text'):
        return value.replace(';', '；')
    return VALUE_ZH.get(value, value)


def original_observations(handoff: Path):
    visual = (handoff / 'repo/docs/multimodal_visual_mlp_control.md').read_text(encoding='utf-8')
    text = (handoff / 'repo/docs/multimodal_text_robustness.md').read_text(encoding='utf-8')
    obs = {}
    for line in visual.splitlines():
        m = re.match(r'\|\s*(validation_\d{6})\s*\|\s*\d\s*\|\s*[\d/]+\s*\|\s*[\d/]+\s*\|\s*(.+?)\s*\|\s*$', line)
        if m:
            obs[m.group(1)] = m.group(2)
    m = re.search(r'例如 `validation_000078`.+?因果依据。', text, flags=re.S)
    obs['validation_000078'] = ' '.join(m.group(0).split())
    general = '（文本文档未逐例说明，仅总述：）这些是稳定行为子集，不是所有翻转数量。删词、替换可能损坏否定词或关键内容；原标签保留用于受损输入压力测试，不保证语义仍完全相同。'
    return obs, general


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--handoff', type=Path, required=True)
    parser.add_argument('--draft', type=Path, required=True)
    args = parser.parse_args()
    with (args.final / 'semantic_review_samples.csv').open(encoding='utf-8', newline='') as stream:
        records = list(csv.DictReader(stream))
    for name in ('语义复核样本表.csv', 'core_cases_13.csv'):
        if (args.final / name).exists():
            raise FileExistsError(args.final / name)
    with (args.final / '语义复核样本表.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([zh for _, zh in COLUMNS])
        for r in records:
            writer.writerow([zh_value(col, str(r[col])) for col, _ in COLUMNS])
    main_checks = json.loads((args.draft / 'main_session_core_checks.json').read_text(encoding='utf-8'))['cases']
    finals_path = args.draft / 'core_final_verdicts.json'
    finals = json.loads(finals_path.read_text(encoding='utf-8'))['cases'] if finals_path.is_file() else {}
    obs, general = original_observations(args.handoff)
    core = [r for r in records if 'core_case' in r['strata'].split(';')]
    if len(core) != 13:
        raise ValueError(f'expected 13 core cases, found {len(core)}')
    with (args.final / 'core_cases_13.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['样本编号', '核心案例角色', '数据集标签（等级/幽默）', '盲审票 A/B/C', '最终判断（严格定义）', '是否嘲弄/挖苦',
                         '标签评估', '边界类型', '原报告观察（原文）', 'AI 裁决判定', 'AI 裁决意见', '主审判定', '主审意见',
                         '最终判定', '最终说明', '人工确认'])
        for r in core:
            sid = r['sample_id']
            final = finals.get(sid, {})
            writer.writerow([sid, zh_value('core_case_roles', r['core_case_roles']),
                             f"{r['label_binary']}（{r['label_sarcasm_4level']} / {r['label_humor']}）", r['blind_votes'],
                             r['final_sarcasm'], zh_value('mocking_or_ridicule', r['mocking_or_ridicule']),
                             zh_value('label_assessment', r['label_assessment']), zh_value('boundary_types', r['boundary_types']),
                             obs.get(sid, general), zh_value('core_verdict', r['core_verdict']), r['core_comment_zh'],
                             VALUE_ZH[main_checks[sid]['verdict']], main_checks[sid]['zh'],
                             VALUE_ZH[final.get('verdict', main_checks[sid]['verdict'])], final.get('zh', '与主审意见相同'),
                             '待人工确认'])
    print(f'wrote {len(records)} rows + 13 core cases')


if __name__ == '__main__':
    main()
