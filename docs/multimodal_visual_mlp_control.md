# 多模态视觉鲁棒性：补齐图片 MLP 对照（2026-11-04）

## 结论

补齐相同 MLP 设计的图片单模态对照后，**clean 上仍没有观察到融合提升**。
图片 MLP 为 0.545903 ± 0.010833，多模态为 0.536389 ± 0.006729。
强模糊与轻、中遮挡下融合的平均分较高，但各条件的绝对分数差值区间均跨过 0，
目前只能称为局部鲁棒性收益的迹象，不能称为已经证明稳定提升。

本轮复用既有权重，新增的是对照评估与案例分析；没有训练新模型，也没有挑选新超参数。
数据集没有修改，Test 没有评分，GitHub 没有推送或合并。

## 比较是否公平

- 同一批 validation 699 条，class 0 = 161，class 1 = 538；相同 ID、标签与顺序。
- 同一份图片组提供的 8 条件 CLIP 原始 pooler_output 缓存，扰动 seed = 2026。
- 两模型均对每个模态做 L2 归一化，ReLU、dropout 0.2、隐藏层 512、输出层 2。
- 两模型均使用既有 seed 42、43、44 的最佳验证 epoch 权重，阈值固定 0.5。
- 配置核对包括 weighted CE、AdamW、lr 1e-3、weight decay 1e-4、batch 16、30 epochs。
- 三个图片 MLP 权重的 SHA256 均匹配 `docs/checkpoints_manifest.csv`；新 clean Macro-F1 与各自 checkpoint 保存值完全一致。
- 图片 MLP 的输入为 768 维、394,754 参数；融合为 1536 维、787,970 参数。
  **相同 MLP 设计不等于参数量完全相同**，这仍不是严格隔离文本因果贡献的实验。
- 图片 linear 为图片组既有参考，不作为同结构对照。其本轮权重来源限制沿用此前报告。

## 完整结果

以下均为 3 个既有训练 seed 的均值；详细 sample SD、逐 seed 数字和指标在输出 CSV 中。
“融合−图片 MLP”为绝对 Macro-F1 差值，0.0200 相当于 2.00 个百分点。

| 条件 | 图片 linear | 图片 MLP | 多模态 MLP | 融合−图片 MLP | 配对 bootstrap 95% 区间 |
|---|---:|---:|---:|---:|---:|
| clean | 0.5299 | 0.5459 | 0.5364 | −0.0095 | [−0.0355, +0.0180] |
| blur σ1 | 0.5034 | 0.5118 | 0.5136 | +0.0019 | [−0.0280, +0.0323] |
| blur σ2 | 0.4599 | 0.5178 | 0.5185 | +0.0008 | [−0.0290, +0.0320] |
| blur σ4 | 0.4635 | 0.4479 | 0.4681 | +0.0202 | [−0.0082, +0.0503] |
| 遮挡 10% | 0.5110 | 0.5123 | 0.5289 | +0.0167 | [−0.0086, +0.0432] |
| 遮挡 25% | 0.4958 | 0.5224 | 0.5406 | +0.0182 | [−0.0072, +0.0444] |
| 遮挡 40% | 0.5109 | 0.5303 | 0.5289 | −0.0014 | [−0.0292, +0.0265] |
| 纯灰图 | 0.4349 | 0.4349 | 0.4348 | −0.0001 | [−0.0034, +0.0050] |

以每个 seed 自身的 fresh clean 为基准，强模糊时图片 MLP 下降 0.0980，多模态下降 0.0683；
遮挡 10% 时分别下降 0.0336 和 0.0074。融合的 clean 起点更低，解释 drop 时必须同时报告绝对分数。
遮挡 10% 的“图片 drop−融合 drop”未经多重比较校正的区间为 [+0.0008, +0.0518]；
其他非 clean 条件该区间均跨 0，不能据此宣称整体显著更鲁棒。

bootstrap 对 699 个样本 ID 做 4,000 次有放回配对重采样，随机种子 20261104；
每次对三个既有 seed 分别计算 Macro-F1 后取均值，再相减。相同重采样索引用于两模型、所有条件及 clean。
区间仅反映这些固定 checkpoint、当前验证集和这一次扰动实例下的样本不确定性；
没有覆盖重新训练或更换遮挡位置的变化，没有多重比较校正，也不是保留 Test 上的确认性结论。

## class 0 与融合行为

clean 的 class-0 F1：图片 linear 0.3301，图片 MLP 0.2695，多模态 0.2772。
融合比图片 MLP 略高，但仍低于 linear。强模糊时，图片 MLP class-0 F1 为 0.0398，
融合为 0.1205；图片 linear 仍为 0.2215。说明主 Macro-F1 和少数类表现并不总同步。

clean 的逐样本交换也显示两类存在取舍：seed 42 下融合新纠正 23 条 class 0，
同时损失原本图片 MLP 判断正确的 11 条；class 1 则只新纠正 17 条，却损失 77 条。
这些数字描述当前模型的错误交换，不能直接证明文本造成了哪种语义偏差。

纯灰图下，图片 MLP 三个 seed 均全部预测为 1；融合 class-0 F1 仅为 0.0039。
保留原始文本后仍未维持 class-0 识别，不能认为这个融合模型已经学会在视觉缺失时可靠地退回文本。
但纯灰图是分布外输入，且不同于删除视觉分支；这不能证明文本特征完全无用。

按三个 seed 全部一致的 clean 行为计：4 条是图片 MLP 全错、融合全对，12 条反之。
这些是极端稳定子集，不是全部错误交换数量，更不是因果贡献计数。
另有 8 条融合在 clean 三个 seed 全错、遮挡 25% 后全对，说明扰动也会纠正原本错误，
不应强制要求各档扰动结果单调下降。遮挡 25% 后总均值略高于 clean 并不代表应该用验证集遮挡来选择新模型。

## 8 个待团队讨论的案例

自动选例规则在 `scripts/analyze_image_mlp_control.py` 中固定：
四类行为各取两个，按 clean 模型均值概率差的绝对值降序，去掉已经选过的样本；
并核验所选原始图片 hash。本轮实际查看了这 8 张原图和原始文本，以下为定性观察，
不是第二位组员完成的人工标注。CSV 中团队人工语义审核状态仍保留 pending。

| ID | 原标签 | 图片 MLP clean（42/43/44） | 融合 clean（42/43/44） | 观察与待讨论点 |
|---|---:|---|---|---|
| validation_000059 | 0 | 1/1/1 | 0/0/0 | 图片含全球变暖 caption，OCR 还含 Imgur 标题；需要区分正文与页面附文，不能仅按“有笑话”判断讽刺。 |
| validation_000514 | 1 | 0/0/0 | 1/1/1 | 标题、人物表情对比、底部附文共存；融合 clean 全对，但遮挡 25% 后全错，收益依赖当前视觉内容。 |
| validation_000564 | 1 | 1/1/1 | 0/0/0 | OCR 主要是短标题 “Fifty Shades of Sheldon”；双关与场景关系可能需要语境，是融合损失候选。不能仅凭预测确定模型原因。 |
| validation_000298 | 0 | 0/0/0 | 1/1/1 | 长 caption 表达指责与反差，但共享原标签为 0；适合团队讨论 sarcasm 与批评/幽默边界，保持原标签。 |
| validation_000605 | 0 | 0/1/1 | 1/1/1 | 夸张笑话，融合遮挡 25% 后变为 0/0/0；只能说视觉扰动改变了决策，不能直接说遮挡去掉了无关背景。 |
| validation_000149 | 1 | 1/0/0 | 0/0/0 | “Be like Bill” 文字与简笔画模板；OCR 有 BILLIS、DOESNTBULLY 等黏连，属于文本噪声检查候选。遮挡 25% 后融合全对。 |
| validation_000028 | 0 | 1/1/1 | 0/0/0 | 反应图加上下 caption；OCR 的 HATD 与图片上的 HARD 不一致。融合灰图后全变 1，不能视作文本可靠回退。 |
| validation_000633 | 0 | 1/1/1 | 1/0/0 | 角色图片与长 caption；融合灰图后全变 1。可讨论幽默、角色背景与标注边界，但不能据此改标签。 |

目前没有重建并逐个查看遮挡后的像素图，关于“遮挡了哪里”的解释均未作断言。
图像扰动会同时破坏图内文字，因此不能当成仅破坏非文字视觉语义的实验。

## 输出与复现

工作目录：`D:/Meme_Project/multimodal-visual-validation`。

输出根目录：`outputs/multimodal_visual/image_mlp_control_20261104/`。

- `validation/`：24 份共享七列预测、逐 seed 指标、均值/SD、clean 检查及权重/缓存/源代码 hashes。
- `analysis/comparison.csv`、`comparison_by_seed.csv`：与旧融合输出的配对对照。
- `analysis/paired_correctness_by_class.csv`：按类分别记录两模型对错交换。
- `analysis/review_cases.csv`：8 条原始文本、图片路径与三个条件下的预测/概率。
- `analysis/three_model_comparison.png`：三模型 Macro-F1、class-0 F1 曲线；已目视检查。
- `analysis/audit.json`：48 组 × 699 行预测的独立复算与分析来源。
- `smoke/`：8 条冒烟测试，不能用于报告正式效果。

所需权重已从本地原始 ZIP 选择性恢复，无需再次下载，清单见 Project 的 `Assets/multimodal_yi/README.md`。
Git 只保留脚本、测试、文档；缓存、权重和完整结果保持本地。共享时需要另外提供带 hash 的资产包。

在 PowerShell 项目根目录执行；新的执行必须换输出目录，脚本拒绝覆盖：

```powershell
$python = 'D:\Meme_Project\meme-sarcasm-robustness\.venv\Scripts\python.exe'
$bundle = 'D:\Meme_Project\Reviews\visual_handoff_20261103_review_20261104\multimodal-visual-handoff-20261103 3'
$data = 'D:\MemeProject\data\MMSoc_Memotion_exported'
$fusion = 'outputs/multimodal_visual/visual_v1_20261104/validation'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $python scripts/evaluate_image_mlp_control.py --bundle $bundle --data $data --fusion-run $fusion --out outputs/multimodal_visual/image_mlp_control_reproduction/smoke --limit 8
if ($LASTEXITCODE -ne 0) { throw 'Smoke failed' }
& $python scripts/evaluate_image_mlp_control.py --bundle $bundle --data $data --fusion-run $fusion --out outputs/multimodal_visual/image_mlp_control_reproduction/validation
if ($LASTEXITCODE -ne 0) { throw 'Validation failed' }
& $python scripts/analyze_image_mlp_control.py --control outputs/multimodal_visual/image_mlp_control_reproduction/validation --fusion $fusion --bundle $bundle --data $data
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
& $python -m unittest discover -s tests -p 'test_*control.py'
```

## 接下来做什么

1. 保留这批模型与结果，不把融合 clean 未提升包装成成功。团队确认视觉协议后再锁定最终版本；当前文件仍标记 proposed_unconfirmed。
2. 补齐团队对 8 例的独立语义审核，重点讨论 OCR 附文、字符错误和 sarcasm/幽默边界，只记录，不改共享数据。
3. 下一轮优先完成对称的文本扰动评估：固定字符删除/替换、单词删除协议；原图保持不变，同样三个 seed，与文本单模态 MLP 对照。先记录协议再运行，避免结果导向选扰动。
   此项现已按 `text_v1_proposed` 完成，详见 [文本鲁棒性报告](multimodal_text_robustness.md)。
4. 如果随后做模型改善，只预先指定一个可检验假设，例如在训练集做模态 dropout 来改善灰图时的回退；它需要 Train 缓存与训练记录。本轮没有实施，也不能保证有效。不重复此前已做过的容量和正则化大范围扫描。
5. 冻结模型与协议后，一次性跑保留 Test，再汇总三模型鲁棒性结论。

English summary: the existing fusion model does not improve clean validation Macro-F1 over the image-only MLP control. It has higher mean scores under strong blur and 10–25% occlusion, but every absolute-score paired bootstrap interval includes zero. Gray-input class-0 performance remains near zero. This is an audited robustness/control result, not a newly trained or statistically confirmed model improvement.
