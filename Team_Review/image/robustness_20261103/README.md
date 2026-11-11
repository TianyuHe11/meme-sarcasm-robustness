# Image visual robustness, 2026-11-03 / 图片视觉鲁棒性

Three formal image heads (seeds 42, 43, 44) evaluated on the 699 validation samples under eight visual conditions. Validation only; no retraining, no threshold tuning, no Test scoring. Protocol `visual_v1_proposed` is still **proposed_unconfirmed**. Method, commands and how to read the numbers are in [docs/Image_Visual_Robustness.md](../../../docs/Image_Visual_Robustness.md).

三个正式图片分类头（seed 42、43、44）在 699 条验证样本、8 个视觉条件下的评估。仅使用 Validation；未重新训练、未调阈值、未评分 Test。协议 `visual_v1_proposed` 仍为 **proposed_unconfirmed**。方法、命令和解读方式见 [docs/Image_Visual_Robustness.md](../../../docs/Image_Visual_Robustness.md)。

## Start here / 先看这些

| Goal / 目的 | Open / 查看 |
|---|---|
| Mean and seed SD per condition / 各条件均值与种子标准差 | [report/aggregate.csv](report/aggregate.csv), [report/report.html](report/report.html) |
| Sample-bootstrap intervals, AUROC, predicted-class-0 counts / 样本区间、AUROC、预测为 0 的数量 | [uncertainty/summary.csv](uncertainty/summary.csv), [uncertainty/uncertainty_curves.png](uncertainty/uncertainty_curves.png) |
| What the perturbations look like / 扰动样例 | [preview/preview.png](preview/preview.png) |
| Eight reviewed failure cases / 8 个已复核的失败案例 | [failure_cases/case_review_final.html](failure_cases/case_review_final.html), [failure_cases/visual_failure_cases_final.csv](failure_cases/visual_failure_cases_final.csv) |
| Random-image replacement diagnostic / 随机替换诊断 | [run/replacement_diagnostics.csv](run/replacement_diagnostics.csv), [report/replacement_summary.json](report/replacement_summary.json) |

## Contents / 目录内容

- `run/`: evaluator output of run `20261103_175607_053196_full_validation`: 24 prediction files (8 conditions × 3 seeds, 699 rows each), `metrics.csv`, the clean check against each head's training-time metrics, the replacement diagnostic with its donor map, and the effective protocol and processor configuration.
- `report/`: output of `scripts/summarize_image_robustness.py` for that run: three-seed mean and sample SD, recomputed per-seed metrics, the three original curves and the automatically listed failure-case candidates.
- `uncertainty/`: output of `scripts/analyze_image_robustness_uncertainty.py` (added 2026-11-09): paired bootstrap over samples, AUROC, prediction counts and a label-permutation reference.
- `preview/`: six validation samples under all eight conditions, as the model sees them after the 224×224 center crop, with the inspection checklist.
- `failure_cases/`: eight additional cases with images, per-seed predictions, the reviewed table and a note on who did what.
- `sample_manifest.csv`, `image_feature_provenance.json`: the 699 sample IDs with image and text hashes, and the environment the features were encoded in.

- `run/`：`20261103_175607_053196_full_validation` 的评估输出：24 份预测（8 条件 × 3 种子，每份 699 行）、`metrics.csv`、与各分类头训练时指标的 clean 核对、替换诊断及其 donor 映射、实际生效的协议和 processor 配置。
- `report/`：`scripts/summarize_image_robustness.py` 对该次运行的输出：三种子均值和样本标准差、重算的逐种子指标、三张原始曲线和自动列出的失败候选。
- `uncertainty/`：`scripts/analyze_image_robustness_uncertainty.py` 的输出（2026-11-09 新增）：样本配对 bootstrap、AUROC、预测数量和标签置换参考。
- `preview/`：6 个验证样本在 8 个条件下的样子，即模型在 224×224 中心裁切后实际看到的输入，附检查表。
- `failure_cases/`：新增 8 例，含图片、逐种子预测、复核后的表格和分工说明。
- `sample_manifest.csv`、`image_feature_provenance.json`：699 个 sample ID 及图片、文字哈希，以及特征编码环境。

## Provenance / 来源说明

At initial import, everything under `run/`, `report/`, `preview/` and `failure_cases/` was a byte-for-byte copy of the original output, with two exceptions: `run/manifest.json` and `report/report_manifest.json` had machine-specific absolute paths replaced by placeholders. Each records the placeholders and the SHA-256 of its original file under `path_redaction`; no other value was changed. Feature tensors, per-sample perturbation metadata and `source_images.csv` are listed in `run/manifest.json` but are not versioned; they are in the handoff archive described in the main document. Predictions regenerated from the three heads and the archived features match these files with no label disagreement (largest probability difference 6e-7).

首次导入时，`run/`、`report/`、`preview/`、`failure_cases/` 下的文件都是原始输出的逐字节副本，只有两处例外：`run/manifest.json` 和 `report/report_manifest.json` 中与本机相关的绝对路径被替换为占位符。两个文件都在 `path_redaction` 下记录了占位符和原文件的 SHA-256，其余取值未改。特征张量、逐样本扰动元数据和 `source_images.csv` 列在 `run/manifest.json` 中但不进 Git，位于主文档所述的交接压缩包内。用三个分类头和压缩包内的特征重新推出的预测与这些文件没有标签差异（最大概率差 6e-7）。

On 2026-11-10, `failure_cases/case_review_final.html` was expanded into a complete Chinese-English reader. Only presentation and translation changed; source CSVs, images and prediction values remain unchanged. The HTML hash and presentation history are recorded in `failure_cases/manifest.json`. The translation update itself did not claim another human sign-off; the subsequent personal confirmation is recorded below.

2026-11-10，`failure_cases/case_review_final.html` 补齐为完整中英对照阅读版，仅更新展示与翻译；原始 CSV、图片和预测值未改。页面哈希及展示修订记录见 `failure_cases/manifest.json`；翻译更新本身不新增人工签认，随后本人确认见下方。

## Status / 状态

| Item / 事项 | Status / 状态 |
|---|---|
| Three seeds, eight conditions, 24 prediction files / 三种子、8 条件、24 份预测 | done / 完成 |
| Perturbation sample sheet inspected by a group member, 2026-11-09 / 扰动样例图已由组员检查 | done, see [preview/review_checklist.csv](preview/review_checklist.csv) / 完成 |
| Eight additional failure cases reviewed by a group member / 8 个新增案例经组员复核 | done / 完成 |
| Protocol confirmed by image and multimodal groups / 两组确认协议 | pending / 待完成 |
| Second image-group member reruns and reviews the pull request / 另一位图片组成员复跑并审核 PR | Numerical reproduction and personal visual review complete; GitHub review submission separate / 数值复跑与本人图片复核完成，GitHub Review 单独提交 |
| Test evaluation / Test 评估 | not run, by design / 按计划未做 |

Second-member record / 第二位成员记录：Zhihan Zhu, 2026-11-11, Windows 10, Intel i7-12700K, CPU (8 threads). Full 699 × 8 × 3 evaluation: **COMPARISON OK**, zero label disagreements, zero Macro-F1 difference; maximum probability difference **1.16e-5**. Commands, image checks and nonblocking notes / 命令、图片核验及非阻断备注：[Second_Member_Review_Zhihan_20261110.md](Second_Member_Review_Zhihan_20261110.md).


Personal visual confirmation / 本人人工确认：**Zhihan Zhu** has personally checked the **six-sample perturbation preview sheet** and **all eight cases in the complete Chinese-English reader**, and confirmed in this chat that there are no other issues. The earlier program rerun remains Codex-assisted; this is a separate personal visual confirmation. [Confirmation record](Human_Confirmation_Zhihan_20261110.json).

**Zhihan Zhu** 已本人检查 **6 张图片的扰动预览图**及 **8 个失败案例的完整中英双语阅读版**，并在本聊天确认均无其他问题。先前程序复跑仍记录为 Codex 辅助，本次为独立的本人图片复核确认。[确认记录](Human_Confirmation_Zhihan_20261110.json)。两组协议确认、GitHub Review 提交及 PR 合并仍单独处理。
