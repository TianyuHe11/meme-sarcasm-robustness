> **Documentation note, October 7:** Historical pre-fix audit. The four reported defects were subsequently fixed and tested; see [the verified fixes](../code_fixes/Code_Fixes_Verification.md). The original audit text below is retained. Use the [current reproduction guide](../../README.md) for runnable commands.

# 第一阶段完成情况与潜在问题检查

检查日期：2026-10-06（America/Los_Angeles）。范围：项目总 README 规定的第一阶段，截止 2026-10-14。依据为当前本地文件、实际运行检查和既有复现证据。

## 结论

**图片组的最低技术交付已满足，现有结果有效，本机复现通过。尚不宜宣称整个项目完全符合阶段要求。**

图片组仍有运行文档和实验日志需要收尾，并存在四项已确认、尚未修复的代码问题。文字组和多模态组在本地只有占位文件，缺少代码、配置、checkpoint 和正式输出；这不能证明其他组员的机器上也未完成，但本文件夹无法提供其验收证据。

本次未修改模型代码、数据标签、人工检查表、原始输出或现有 checkpoint。未训练新模型、重新提取 CLIP 特征或计算 Test 指标。检查 Test 图片能否读取不属于 Test 模型评估。

## 图片组的十项验收要求

| 要求 | 状态 | 依据及待办 |
|---|---|---|
| 1. 训练脚本 | 已具备 | train.py；原实验、本机独立训练及此前完整重训均有输出和日志。此次核对 30 轮记录和最佳第 7 轮。 |
| 2. 验证/评估脚本 | 已具备 | evaluate.py；此次使用相同模型和预测函数重载两个 checkpoint，在本机缓存上重新推理。 |
| 3. GitHub 之外的最佳 checkpoint | 已具备 | 原实验和本机实验各有 best.pt，Team_Review 也有已核对副本。不能从本地确认 Drive 上传状态。 |
| 4. 共享代码计算的 Validation 指标 | 通过 | Macro-F1、Accuracy 和每类 Precision/Recall/F1 独立复算一致。 |
| 5. Confusion Matrix | 已具备 | 两份正式实验都有 PNG；本机矩阵为 [[59,102],[159,379]]。 |
| 6. 规范预测 CSV | 通过 | 两份 CSV 均为 699 行、规定七列；编号、标签、概率范围和阈值决策均通过检查。 |
| 7. 完整训练配置 | 通过 | seed 42、阈值 0.5、冻结 CLIP ViT-B/32、revision 3d74acf、768 维 pooler_output、weighted CE、AdamW、batch 64、30 轮；类别权重符合 Train 计数。 |
| 8. 准确运行命令的小组 README | 需修订 | 文档和安全复现脚本存在，但本机实验 README 的提取目录与训练所用缓存不同；照抄既有 run_id 还会覆盖旧实验。 |
| 9. 已知问题与未完成任务列表 | 已有，状态需更新 | 图片组指南和程序检查报告有列表，但复现复选框及部分协作状态过时。 |
| 10. 第二名成员成功复现 | 通过 | Yuxiang 原结果 0.526579；Zhihan 独立训练 0.527606，差 0.001027，小于容差 0.01；共享 checkpoint 本机复评为 0.529162，也通过。实验日志尚未补录。 |

## 本次实际检查

- pip check 通过，当前系统适用的锁定依赖无版本不符。
- Train 5593、Validation 699、Test 700，总计 6992。编号唯一、split 编号互不重叠、标签映射和计数正确。
- 6992 张图片均可由共享 loader 读取。已有截断图片仍使用 loader 的容错设置，没有修复原文件。
- 本机 Train/Validation 特征为 [5593,768]/[699,768]，float32；编号、顺序、标签及有限性均通过。
- 两份正式预测的全部分类指标和最佳轮次与保存文件一致。
- 原 checkpoint 重算与此前保存的本机共享-checkpoint 复评 CSV 逐字节一致；本机独立 checkpoint 重算与本机训练 CSV 逐字节一致。两者分类差异都为 0。原 checkpoint 的比较对象不是 RTX 5090 原预测。
- 人工表 32 个唯一样本，每类 8 个，标签/预测/概率与本机结果一致，Reviewer 都为 Zhihan Zhu。
- src 和 scripts 共 20 个 Python 文件通过 AST 解析。
- 原包 40 个文件仍匹配既有 SHA-256；本次运行前后正式输出和 checkpoint 无变化。
- 当前没有 Test 预测文件，本机正式缓存没有 test.pt；这不能证明所有外部运行历史。

逐项结果在 checks.json，命令输出在同目录的日志中，重算 CSV 单独保存在 checkpoint_replay/。本次只重新推理，没有再跑完整训练或重新提取图像特征。

## 尚未修复的代码问题

以下四项此前已在隔离目录实际触发。当前相关源文件仍与原包一致；此次没有重复进行覆盖实验。

| 优先级 | 问题与位置 | 影响和建议 |
|---|---|---|
| P1 | 同名实验会被覆盖：src/image/train.py:73–74,126–139 | 重跑既有 run_id 会覆盖 checkpoint、预测和配置。应默认拒绝旧目录，覆盖需要显式启用。修复前使用新的 run_id 和带目录保护的复现脚本。 |
| P1 | 限量提取覆盖缓存，训练不核对完整性：extract_features.py:77,92,112；train.py:38–40,81–82 | --limit 128 可替换正式缓存，部分数据仍被当成正式实验。应隔离 smoke 缓存，并核对样本数、编号、标签、维度、有限性和编码器/特征来源。 |
| P2 | 复现差异不返回失败：evaluate.py:73–79；reproduce_image.ps1:25–37 | 打印 DIFFERENT 后自动流程仍可能 Finished；独立训练与参考值的容差也没有强制核对。应超限返回非零，并检查独立训练及 checkpoint 重载。 |
| P2 | 六位小数舍入可改变阈值解释：src/common/metrics.py:80；verify_predictions.py:47–50 | 原 P=0.4999997913837433 预测 0，导出为 0.500000，检查器却要求 1。应保存足够概率精度，保留原决策，避免通过重新阈值化舍入概率改变结果。 |

历史证据：outputs/review/20261001_program_recheck/report_中文版.md 和 checks.json；Team_Review/program_review 已有副本。这些问题未损坏本次核验的正式结果，但影响今后重跑和批量实验的可靠性。

## 文档与协作待办

1. **运行文档与日志。** 本机实验 README 第 8 行提取到默认缓存，第 9 行却从本机专用缓存训练，应统一 --out_dir/--features_dir，并使用新 run_id。docs/experiment_log.md 只有 Yuxiang 一行，应补入已完成的 Zhihan 复现；图片组 README 的复现复选框也应更新。
2. **多模态接口。** 接口说明仍标记待回复。需要确认 768 维 pooler_output、相同 revision 和 processor、文字 pooling、额外 L2 归一化、拼接顺序和 sample_id 对齐。当前文档正确地区分了已核对实现与待确认建议。
3. **仓库和共享存储。** 当前本地副本没有 .git，无法核实 private GitHub、分支/PR、推送和 Drive 上传。已有本地 checkpoint 满足保存要求，但不能自动证明组员已收到文件。
4. **数据来源证明。** 本地数据一致性通过，但未找到可核对的团队正式数据 ZIP SHA-256。代码 ZIP 的哈希不能替代数据 ZIP 的哈希；revision cdb15b6 的来源身份需要补充团队数据包校验记录。
5. **其他两组的交付。** 本地 src/text 和 src/multimodal 仅有 __init__.py，没有相应配置、结果或 checkpoint。需从组员取得训练/评估代码、699 行预测、全部指标、配置、README 和复现证据。不要把本地缺失表述为其他组员没有完成。

## 人工分析的潜在问题

表格结构和预测数据一致，人工解释仍是待复核的分析记录。

- 3 条不确定：validation_000042、validation_000050、validation_000284。
- 3 条人工意见与标签不一致：validation_000562、validation_000589、validation_000412。不能据此直接改标签或删样本。
- validation_000500：现有解释称画面“隐藏/遮挡”形成反差，重新查看图集未见足够明确的证据，需要人物/原梗语境，原“高”把握偏强。
- validation_000371：仅凭父亲寻找 Nemo、Nemo 询问父亲，不足以确认讽刺性剧情反转，也未解释另一条鱼的作用，需要原梗背景。
- 上述两条来自聊天前段的辅助解释，之前写得过于确定。本次只指出需复核，没有改动用户已修改的表格。
- 绿框只是近似裁剪范围。多数“缩小后是否清楚”的记录尚未逐条对照实际 224×224 输入。现有官方 processor 输入对照只有 validation_000154、validation_000377、validation_000563。
- 裁剪与错误同时出现不证明因果；应比较完整图、裁剪图或恢复文字后的结果。32 个选定样本不能代表整个 Validation 的错误分布。
- 原实验 error_analysis/summary.md 的 no measurable crop effect 不应当作裁剪无影响的证明：形状分组并非随机对照，标签分布也不同。

## 10 月 14 日前的处理顺序

1. 收齐其他两组的正式交付，确认数据来源、共享位置和多模态接口。
2. 修正复现命令，补齐实验日志和已完成任务状态。
3. 先保护实验目录和缓存，再完善失败退出码与概率保存精度。
4. 独立复核有歧义和解释不足的人工记录，保留原标签，将待验证原因写成假设。

多随机种子、解冻 CLIP、cross-attention、完整微调、额外调参和 Test 分数不是本阶段必需项。本机少数类 F1_0=0.311346、曲线波动属于后续研究问题，不构成最低交付不合格。Macro-F1=0.527606 高于多数类基线约 0.4349；Accuracy=0.626609 低于多数类策略约 0.7697，不应单凭 Accuracy 否定按 Macro-F1 选择的基线。
