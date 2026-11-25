# 给 Yi：本周多模态成果与后续整合

本周成果交接到 `multimodal_yi`，由你复查后按团队流程合入 main。
本目录内 `INTEGRATION_CHECK.json` 的 `remote_push_performed: false` 是此前本地检查完成时的历史记录；
它不是本次分支发布状态。main 不在本次推送范围。

## 从哪里开始

1. [README.md](README.md)：完整结果、复现命令、资产路径与限制。
2. [POSTER_COPY.md](POSTER_COPY.md) 和 `figures/`：中英文文案、5 张 PNG/SVG。
3. [CASE_NOTES.md](CASE_NOTES.md) 和 `cases/case_review.csv`：6 个案例的 AI 辅助核查，人工确认仍待填。

与旧结果相比，模型/clean 分数没变；新评估直接使用文字组保存的 6,291 条扰动文本。
融合在 20% 字符替换下 macro-F1=0.513506，text MLP=0.324614；这不是新训练带来的提升。
Clean 相对 image MLP 没有明确优势，三档模糊下相对文字对照的配对 CI 均包含 0。
字符替换下融合约 22.7% 的预测改变，不能说它完全忽略文字。

## 需要你复查的部分

- 先按 README 的 A 路线重算统计，不需要数据集或模型。记录环境、命令、退出码和指标比较。
- 有原11月4日资产包及共享数据集时，按 B 路线先 smoke、再完整推理；记录预测差异和概率差异。
- 核对案例原图、文字、数据标签和预测，填写人工确认字段。优先审阅推荐的 000028/000029 poster 案例。
- 保留原数据和 Test；这次不需要重复旧训练、调参或新增图片组实验。

## 合入 main 的方式

当前 `multimodal_yi` 与 main 没有共同 Git 历史。我们已在本地主分支起点验证本周新增模块可独立整合，
无需把 yi 的全部旧历史强行合并进去。本周功能不依赖 yi 的旧 `src` 包。

下面三个提交只涉及独立新增的 `multimodal_week/` 和本交接目录：

- `5db5e37`：代码、固定输入证据、60 组新预测、统计、图和文案。
- `13dd186`：本地 main 整合验证记录。
- `a39e160`：跨平台数值复现说明。

在干净工作树中，可以从最新 main 开整合分支再移入这三个提交：

```bash
git fetch origin
git switch -c multimodal-main-integration origin/main
git cherry-pick 5db5e37 13dd186 a39e160
python -m unittest multimodal_week.test_integrity -v
python -m multimodal_week.analyze --run Team_Review/multimodal/matched_text_20261125/evidence --out outputs/matched_text_main_review
```

然后补充你自己的复查记录、人工案例确认及 main README 入口，再按团队流程合入 main。
如果 main 后续已经有同名内容，先检查并解决具体冲突，不要覆盖其他组的文件。
这只是本周评估模块的整合；不代表 yi 的全部旧训练代码或文字组其他 PR 已被合入。

完整数据集、原图、编码器、检查点、`.venv`、中间特征不在这次 Git 提交里。
Git 中保留可直接重算表格的压缩预测，重新推理的外部资产及 SHA256 见 README 和 `asset_contract.json`。
