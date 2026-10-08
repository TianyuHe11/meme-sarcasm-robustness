# 团队查看入口：图片基线与人工检查 / Team Review — Image Baseline and Manual Review

查看入口：先打开`manual_review/`的中英文检查表，再对照 `manual_review/images/` 中的绿框图集。
此文件夹是现有结果的集中副本；原目录、文件名和实验结构保留。已有项目说明和实验报告继续沿用。

Access instructions: First, open the Chinese and English checklists in `manual_review/`, then cross-reference them with the collection of images featuring green bounding boxes in `manual_review/images/`.
This folder serves as a centralized copy of existing results; the original directory structure, filenames, and experimental layout have been preserved. Existing project descriptions and experiment reports remain in use.

实验快照日期为 2026-10-06，文档检查日期为 2026-10-07（America/Los_Angeles）。
本文件夹保留审查快照；GitHub 整合文件以 `../Image_Handoff_Manifest.csv` 为准。

Experiment snapshot: 2026-10-06; documentation reviewed: 2026-10-07 (America/Los_Angeles).
This folder preserves the review snapshot. For integrated GitHub files, see `../Image_Handoff_Manifest.csv` for the GitHub integration contents.

## 建议阅读顺序 / Read in this order

1. **当前状态：** 先看[英文现状摘要](documentation/Current_Status_English.md)。
   **Current status:** read [the English overview](documentation/Current_Status_English.md).
2. **人工检查：** 打开中文或英文检查表，按样本编号查看对应绿框图。[英文阅读指南](documentation/Manual_Review_Guide_English.md)解释各列和案例分类。
   **Manual review:** open the Chinese or English table and match the sample IDs to the green-box grids. [The English guide](documentation/Manual_Review_Guide_English.md) explains the columns and case types.
3. **复现运行：** 使用[项目命令指南](../README.md)。
   **Reproduction:** use [the project command guide](../README.md).
4. **历史证据：** 程序检查与阶段审计记录的是修复前状态；其中“未修复”的描述属于历史记录，四项修复均已验证通过。
   **Background evidence:** the program review and Phase 1 audit describe the pre-fix state. Their unresolved-bug statements are historical; all four fixes passed verification.

## 文件入口 / Start here

| 查看内容 / What to review | 打开文件 / Open | 说明 / Notes |
|---|---|---|
| 10月6日代码修复 / Verified code fixes, October 6 | [修复报告 / Fix report](code_fixes/Code_Fixes_Verification.md) / [检查结果 / Check results](code_fixes/checks.json) | 四项问题均已修复，包含回归和完整复现证据；旧检查属于历史记录。 / All four issues fixed, with regression/full-reproduction evidence; older reviews are historical. |
| 修复前阶段审计 / Pre-fix Phase 1 audit | [中文报告 / Chinese report](phase_audit/Phase1_Readiness_Audit.md) / [修复前检查 / Pre-fix checks](phase_audit/checks.json) | 记录10月14日要求、当时待办和验证范围。 / Records the October 14 requirements, tasks pending at that time and verification scope. |
| 最终英文人工检查表 / Final English manual review | [Excel](manual_review/Manual_Review_English.xlsx) / [CSV](manual_review/Manual_Review_English.csv) | 32例，检查人Zhihan Zhu；Excel含筛选、换行和歧义标记。 / 32 samples, reviewer Zhihan Zhu; Excel has filters, wrapping and ambiguity highlights. |
| 最终中文人工检查表 / Final Chinese manual review | [Excel](manual_review/Manual_Review_Chinese.xlsx) / [CSV](manual_review/Manual_Review_Chinese.csv) | 相同样本，保留中文意见。 / The same samples with the original Chinese comments. |
| 对应检查图片 / Review images | [误报 / FP](manual_review/images/false_positive_review.png), [漏报 / FN](manual_review/images/false_negative_review.png), [正确讽刺 / TP](manual_review/images/true_positive_review.png), [正确无讽刺 / TN](manual_review/images/true_negative_review.png) | 绿框近似中心裁剪；样本编号与表格对应。 / Green boxes approximate the center crop; sample IDs match the tables. |
| 本机实验结果 / Local results | [实验README / Run README](image_baseline/zhihan_reproduction/README.md) / [混淆矩阵 / Confusion matrix](image_baseline/zhihan_reproduction/confusion_matrix_validation.png) | RTX3080独立训练，完整Validation。 / RTX 3080 independent training on full Validation. |
| 复现对比 / Reproduction findings | [中文历史报告 / Historical Chinese report](documentation/Reproduction_Report_Chinese.md) / [对比数据 / Comparison data](reproduction_evidence/comparison.json) | 区分原始实验、共享checkpoint复评和独立训练。 / Distinguishes the original run, shared-checkpoint reevaluation and independent training. |
| 已修复问题的历史记录 / Historical issues, now fixed | [中文程序检查 / Chinese program review](program_review/Program_Review_Chinese.md) | 同目录保存诊断日志和checks.json。 / Diagnostic logs and checks.json are in the same folder. |
| 图片与多模态接口 / Image-to-multimodal interface | [英文 / English](../docs/Multimodal_Interface_English.md) / [中文 / Chinese](documentation/Multimodal_Interface_Chinese.md) | 图片特征为768维pooler_output；多模态实现见共享决策 D13。 / Image features are 768-d pooler_output; see shared decision D13 for fusion. |

## 结果概览 / Results at a glance

| Validation 实验 / Validation experiment | Macro-F1 | 准确率 / Accuracy | 结果 / Results |
|---|---:|---:|---|
| 原始图片基线（Yuxiang）/ Original image baseline (Yuxiang) | 0.526579 | 0.625179 | [原实验 / Original run](image_baseline/original/README.md) |
| Zhihan本机重评共享checkpoint / Shared checkpoint reevaluated on Zhihan's machine | 0.529162 | 0.626609 | [指标 / Metrics](reproduction_evidence/checkpoint_validation/metrics_validation.json) |
| Zhihan独立训练 / Zhihan's independent training | 0.527606 | 0.626609 | [指标 / Metrics](image_baseline/zhihan_reproduction/metrics_validation.json) |

以上均为图片单模态 CLIP ViT-B/32，seed 42，阈值0.5，在699个Validation样本上评估。
Test尚未评分；0表示无讽刺，1表示有讽刺。

These are image-only CLIP ViT-B/32 results, seed 42, threshold 0.5, evaluated on 699 Validation
samples. Test has not been scored. Labels are 0 = non-sarcastic and 1 = sarcastic.

人工检查从四种预测分类中各选择8例，共32例，并非从全部错误中随机抽样。
人工意见与数据标签分别记录；裁剪原因属于待验证假设，不能仅凭绿框确定因果。

The manual review contains eight examples from each prediction category: 32 selected samples,
not a random sample of all errors. Human judgments are separate from dataset labels.
Crop explanations are hypotheses; the green boxes alone do not establish a cause.

## 文件夹说明 / Folder guide

| 文件夹 / Folder | 内容 / Contents |
|---|---|
| `manual_review/` | 最终中英文XLSX/CSV与绿框图；旧模板留在原工作区。 / Final Chinese/English XLSX/CSV and green-box images; old templates stay in the original workspace. |
| `image_baseline/original/` | 原实验配置、指标、699行预测、训练日志、错误摘要、checkpoint复评与小型分类层checkpoint。 / Original config, metrics, 699-row predictions, training log, error summary, checkpoint reevaluation and small head checkpoint. |
| `image_baseline/zhihan_reproduction/` | 本机独立实验、核心输出、四组错误分析图与分类层checkpoint。 / Independent local run, core outputs, four analysis grids and classifier-head checkpoint. |
| `reproduction_evidence/` | 对比结果、环境、原文件哈希、变化预测、checkpoint复评与分步日志。 / Comparisons, environment, original hashes, changed predictions, checkpoint reevaluation and step logs. |
| `documentation/` | 复现、人工检查、接口、实验日志、决策和图片指南；另有英文摘要。中文历史报告保留中文。 / Reproduction, review, interface, logs, decisions and image guides, plus English summaries; Chinese historical reports retain their language. |
| `configuration/` | 基线配置、依赖文件、特征缓存元信息。 / Baseline config, dependencies and feature metadata. |
| `program_review/` | 历史问题报告和诊断证据；故意构造的错误实验数据不在本包。 / Historical issues and diagnostics; deliberately malformed experiment fixtures are not included. |
| `phase_audit/` | 修复前阶段审计、数据/依赖/预测检查和独立checkpoint复评结果。 / Pre-fix readiness audit, data/dependency/prediction checks and isolated checkpoint replays. |
| `code_fixes/` | 当前修复报告、回归/复现日志、检查记录和修改过的代码副本。 / Current fix report, regression/reproduction logs, receipts and changed source copies. |

历史报告和实验README在状态提示下保留原文；现行指南和实验日志已在10月7日更新。
旧文档中的命令与路径可能指向原项目，应以现行项目README运行。
特征 ZIP 先解压到其他位置，再把其中的 `features/` 复制到仓库根目录；详见 [复现指南](../docs/Image_Reproduction.md)。
`best.pt`只包含分类层，不包含CLIP编码器权重；使用缓存特征复评无需执行编码器。

Historical reports and run READMEs retain their text below status notices; current guides and
experiment logs were updated on October 7. Archived paths may refer to the original project;
use the current project README for commands. `best.pt` contains classifier heads, not CLIP
encoder weights. Extract the feature ZIP separately and copy its `features/` folder into
the repository root; see [the reproduction guide](../docs/Image_Reproduction.md). Cached-feature evaluation does not require encoder inference.

## 本包中的项目与复现文件 / Included project and reproduction files

可运行代码位于仓库根目录。以下入口提供复现命令、阶段要求、图片实现说明和最新验证实验。

Runnable code is at the repository root. The following entries provide commands,
milestone requirements, the image implementation guide and the latest verification run.

- [复现指南 / Portable reproduction guide](../README.md)
- [阶段要求（中文）/ Project milestone requirements, Chinese](../Project_Requirements_Chinese.md)
- [图片代码指南 / Image source guide](../src/image/README.md)
- [最新验证实验 / Latest verification run](../outputs/image/20261006_code_fixes_validation_v2/README.md)

仓库根目录保留运行所需的代码、配置、checkpoint 与精选输出。
完整Train/Validation特征位于单独的 `Image_Features_CLIP_ViTB32_Reviewed_20261007.zip`。
数据集和CLIP预训练权重需另行准备；Test尚未评分。

The repository root preserves the code, config, classifier checkpoints and selected outputs
needed by the commands. Complete Train/Validation features are in the separate
`Image_Features_CLIP_ViTB32_Reviewed_20261007.zip`. Obtain the dataset and pretrained CLIP weights
separately; Test has not been scored.

`manifest.csv` 记录本文件夹所含文件的哈希；`source_snapshot_sha256` 保留文档修改前的来源哈希。
`workspace_inventory.json` 和 `refresh_package.py` 描述作者的原工作区流程，不是组员安装步骤。
本次 GitHub 整合内容以根目录的 `Image_Handoff_Manifest.csv` 为准；历史日志保留原日期和机器路径。

`manifest.csv` hashes the included files; `source_snapshot_sha256` retains earlier source hashes
for updated documents. `workspace_inventory.json` and `refresh_package.py` describe the author's
original workspace workflow, not recipient setup steps. Use root `Image_Handoff_Manifest.csv` for all
main-ZIP contents; historical logs retain their original dates and machine paths.
