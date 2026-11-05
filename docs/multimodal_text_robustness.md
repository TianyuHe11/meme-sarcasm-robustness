# 文本噪声与缺失文本验证（2026-11-04）

## 当前结论

文本扰动这一阶段已完成：同一批 validation 699 条、3 个训练 seed、11 条件，
文本 MLP 与融合 MLP 共 66 组预测。原图固定，复用已有模型，没有训练或挑选新模型。

**融合的 Macro-F1 在合成文本噪声下下降较小，但逐样本预测仍明显不稳定，clean 上也仍未超过图片 MLP。**
20% 字符替换时，文本 MLP 从 0.4862 降到 0.3062，融合从 0.5364 降到 0.5268；
融合预测翻转率却达 21.1%，Accuracy 从 0.6819 降到 0.6032。
因此，总 Macro-F1 的稳定不能直接解释为可靠理解了噪声文本。

这符合项目需要回答的模态依赖问题：当前冻结基线在保留图像、破坏外部文本时，
Macro-F1 的变化相对有限；此前保留文本、换成灰图时接近多数类基线。
两种缺失输入的分布与语义损失不同，且原图仍可能含有文字，所以这是模态依赖迹象，
不能作为隔离了图像背景与文本语义贡献的因果结论。

## 固定了哪些条件

- 完整规则见 [文本扰动协议](text_perturbation_protocol.md)，唯一配置为 `configs/robustness/text_v1_proposed.json`。
- 协议指纹：`ff6e690078fa5391d64764b92da0cc2351a34cef58b779b3bdc456ffb124b834`。
- 状态仍是 `proposed_unconfirmed`，本轮结果不能替代小组协议确认。
- 字符删除/替换各 5%、10%、20%；单词删除 10%、20%、30%；另有 clean 与 `[NO_TEXT]`。
- SHA256 按 sample_id 独立确定位置，扰动 seed = 2026，各档位置嵌套，取整向下，不强制改变短文本。
- 原图使用图片组原始 clean CLIP 缓存；原始标签、ID、顺序、阈值 0.5 不变。
- 本轮文本对照是 **冻结 DistilBERT + MLP 消融模型**，不是文字组微调后的分类模型。
- 图片 MLP 与文本 MLP 均为 768→512→2；融合为 1536→512→2。相同头部设计，参数量不同。
- 所有输出放进新的 ignored 文件夹；没有改动原始数据，没有读取 Test 评分，没有推送 GitHub。

## clean 兼容性与来源核验

三个文本 MLP 权重从 Project 中原始检查点 ZIP 选择性恢复，SHA256 均匹配 `docs/checkpoints_manifest.csv`。
三个融合权重复用此前已校验版本，六个头的 clean Macro-F1 均与 checkpoint 保存值完全相同。
新的融合 clean 预测与上一轮视觉评估的 clean 预测逐条一致，三个 seed 均为 0 个标签分歧。

固定 DistilBERT revision 为 `1c4513b2eedbda136f57676a34eea67aba266e5c`。
本地编码器已复制到 Project 的 `Assets/multimodal_yi/distilbert-base-uncased/<revision>/`，
之后不需要再次访问 Hub 或 Google Drive。
Safetensors 文件 SHA256 为 `5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063`。
CPU float32、BertTokenizer、max length 128、batch 32、first_token；没有梯度或优化器。

重新编码全部 clean 文本与队友缓存的最大特征误差为 8.11e-6，平均绝对误差为 2.13e-7，
低于预先设置的 1e-4 限制。与上一轮 clean 概率最大差分别约 2.12e-6、2.92e-6、1.73e-6。
这些是数值一致性检查，不是重新训练复现。
加载报告只出现预训练 MLM 输出层的多余键；本轮只使用 encoder，clean 数值与分数检查已通过。

## 完整 Macro-F1 结果

均值 ± sample SD（3 个既有训练 seed）；最后一列是融合相对自身 clean 的平均预测翻转比例。

| 条件 | 文本 MLP | 多模态 MLP | 融合翻转率 |
|---|---:|---:|---:|
| clean | 0.4862 ± 0.0079 | 0.5364 ± 0.0067 | 0.0% |
| 字符删除 5% | 0.4806 ± 0.0092 | 0.5242 ± 0.0103 | 5.8% |
| 字符删除 10% | 0.4591 ± 0.0113 | 0.5333 ± 0.0091 | 10.7% |
| 字符删除 20% | 0.4126 ± 0.0355 | 0.5157 ± 0.0098 | 18.3% |
| 字符替换 5% | 0.4763 ± 0.0149 | 0.5287 ± 0.0125 | 7.8% |
| 字符替换 10% | 0.4302 ± 0.0122 | 0.5364 ± 0.0096 | 15.1% |
| 字符替换 20% | 0.3062 ± 0.0233 | 0.5268 ± 0.0077 | 21.1% |
| 单词删除 10% | 0.4783 ± 0.0090 | 0.5314 ± 0.0109 | 3.0% |
| 单词删除 20% | 0.4754 ± 0.0046 | 0.5332 ± 0.0100 | 6.4% |
| 单词删除 30% | 0.4821 ± 0.0051 | 0.5270 ± 0.0073 | 7.7% |
| `[NO_TEXT]` | 0.1872 ± 0.0000 | 0.5156 ± 0.0190 | 24.1% |

同批 clean 图片 MLP 为 **0.5459 ± 0.0108**，本轮所有融合条件的平均值均未超过它。
这只是当前条件与既有 checkpoint 的描述，不是重新训练后的模型改善比较。
字符替换 10% 比 clean 高约 0.00004，远不足以称为提升，更不能选它作为“新最佳模型”。

## 相对 clean 的变化有多确定

对相同样本 ID 做 4,000 次配对重采样，随机种子 20261104。
每次分别计算各 seed 的 Macro-F1 后取均值，报告 clean−扰动的 95% percentile 区间。

| 模型/条件 | 平均下降 | 95% 区间 |
|---|---:|---:|
| 文本 MLP，字符删除 20% | 0.0736 | [0.0354, 0.1125] |
| 文本 MLP，字符替换 20% | 0.1801 | [0.1383, 0.2209] |
| 融合，字符删除 20% | 0.0207 | [−0.0089, 0.0486] |
| 融合，字符替换 20% | 0.0096 | [−0.0194, 0.0385] |
| 融合，单词删除 30% | 0.0094 | [−0.0097, 0.0294] |
| 融合，`[NO_TEXT]` | 0.0208 | [−0.0107, 0.0513] |

融合所有非 clean 条件的 Macro-F1 下降区间均跨 0。
区间仅覆盖固定权重、固定验证集、这一次合成噪声实例下的样本变化；
没有多重比较校正，没有覆盖更换噪声位置或重新训练的不确定性。
区间跨 0 也不等于证明输入损坏无影响，逐样本翻转和其他指标已显示明显变化。

## 为什么需要同时看类别与 Accuracy

20% 字符替换时，融合的 class-0 recall 从 0.2671 升至 0.4451，
class-1 recall 从 0.8061 降至 0.6506，Accuracy 从 0.6819 降至 0.6032。
class-0 F1 从 0.2772 升至 0.3388，与 class-1 的损失部分抵消，因而 Macro-F1 仅下降 0.0096。
平均绝对预测概率变化为 0.1816；文本分支仍明显影响决策，尚未带来可靠的 clean 净收益。

文本 MLP 的同一条件下，class-0 recall 升至 0.7950、class-1 recall 降至 0.1636，
反映决策向 class 0 偏移；不能把 class-0 单项上升解释为整体识别能力改善。
缺失文本时，三个文本 MLP 都把全部 699 条判为 0，所以 Macro-F1 = 0.1872，
class-0 F1 = 0.3744。这个单项 F1 更高来自退化的常量预测。

`[NO_TEXT]` 条件下融合仍使用该字符串的非零 embedding，原图也保留；
它不同于真正删除文本分支，更不能用其结果替代图片单模态模型。
此前纯灰图条件融合为 0.4348、class-0 F1 约 0.0039；
当前缺失文本为 0.5156、class-0 F1 为 0.3348，支持继续研究视觉缺失时的回退能力。

## 扰动是否真正生效

名义率与实际率不同，因为每条文本单独向下取整。

| 条件 | tokenizer 输入改变的样本数/699 | 全部可选单位加权实际率 |
|---|---:|---:|
| 字符操作 5% | 667 | 4.30% |
| 字符操作 10% | 693 | 9.33% |
| 字符操作 20% | 698 | 19.39% |
| 单词删除 10% | 489 | 6.86% |
| 单词删除 20% | 669 | 17.31% |
| 单词删除 30% | 680 | 27.00% |

字符替换 20% 导致 2 条文本超过 max length 128，被截断；其他条件均为 0。
该条件的损伤同时包含分词碎片化与这两例截断，不应宣称单纯测量字符替换的独立影响。
原始文本中的拼写错误、网页附文和水印没有被“清洗修正”，与共享数据保持一致。

## 行为案例

`analysis/review_cases.csv` 保存 6 行行为例（其中一个 ID 在两个条件出现，因此为 5 个唯一 meme），
每个条件各选一条三个 seed 全部由对变错、全部由错变对的样本；
优先选择平均绝对概率变化最大者，语义审核仍标记 pending。

- 字符替换 20%：28 条样本三个 seed 全部由对变错，14 条全部由错变对。
- 单词删除 30%：对应为 3 条和 1 条。
- 缺失文本：对应为 40 条和 15 条。

这些是稳定行为子集，不是所有翻转数量。
例如 `validation_000078` 的 “When your aunt gets you the socks you wanted for xmas HBO boredpanda.com”
删词后成为 “When  aunt gets you  socks you wanted for xmas HBO ”，融合由 1/1/1 变为 0/0/0。
这说明实际输入和判断发生变化；不能仅凭该例认定被删词是模型的因果依据。
删词、替换可能损坏否定词或关键内容；原标签保留用于受损输入压力测试，不保证语义仍完全相同。

## 输出与复现

本地工作目录：`D:/Meme_Project/multimodal-visual-validation`，仍为本地 `multimodal-visual-validation` 分支。
原 `meme-sarcasm-robustness` 工作目录的分支与源码保持原样。

输出根目录：`outputs/multimodal_text/text_v1_20261104/`。

- `validation/manifest.json`：协议、权重/模型/源代码/input/output hashes、环境、clean 检查。
- `validation/texts/*.jsonl`：11×699 = 7,689 条原始/派生字符串、变更位置、分词生效与截断记录。
- `validation/features/*.pt`：派生文本特征，供下次复用与审计。
- `validation/predictions/<model>/<condition>/seed*.csv`：66 份统一七列预测。
- `validation/{metrics,aggregate,effective_text_changes,clean_reference_comparison}.csv`：完整指标。
- `analysis/verified_comparison.csv`：独立复算、配对区间。
- `analysis/{text_noise_curves,text_missing_diagnostic}.png`：均值/SD 对照图，已目视检查。
- `analysis/{audit.json,clean_prediction_drift.csv,review_cases.csv}`：核验和案例。
- `smoke/` 为 8 条调通测试，不用其分数报告正式效果。

以下在 PowerShell 项目根目录运行；复现必须使用新目录，脚本拒绝覆盖已有输出。

```powershell
$python = 'D:\Meme_Project\meme-sarcasm-robustness\.venv\Scripts\python.exe'
$bundle = 'D:\Meme_Project\Reviews\visual_handoff_20261103_review_20261104\multimodal-visual-handoff-20261103 3'
$data = 'D:\MemeProject\data\MMSoc_Memotion_exported'
$encoder = 'D:\Meme_Project\Assets\multimodal_yi\distilbert-base-uncased\1c4513b2eedbda136f57676a34eea67aba266e5c'
$fusion = 'outputs/multimodal_visual/visual_v1_20261104/validation'
$image = 'outputs/multimodal_visual/image_mlp_control_20261104/validation'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $python -m unittest discover -s tests -p 'test_text_perturbations.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
& $python scripts/evaluate_text_robustness.py --bundle $bundle --data $data --model-dir $encoder --fusion-run $fusion --out outputs/multimodal_text/text_v1_reproduction/smoke --limit 8
if ($LASTEXITCODE -ne 0) { throw 'Smoke failed' }
& $python scripts/evaluate_text_robustness.py --bundle $bundle --data $data --model-dir $encoder --fusion-run $fusion --out outputs/multimodal_text/text_v1_reproduction/validation
if ($LASTEXITCODE -ne 0) { throw 'Validation failed' }
& $python scripts/analyze_text_robustness.py --run outputs/multimodal_text/text_v1_reproduction/validation --data $data --bundle $bundle --image-control $image --fusion-reference $fusion
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
```

Git 核心文件为协议、扰动模块、两个脚本、测试和这份报告。
编码器、分类头、数据、派生字符串、特征、完整结果保持本地；共享时提供带 hash 的资产包。

## 下一次开发的具体目标

视觉与文本两侧的冻结基线压力测试现已具备。先让小组审核协议与案例，保持保留 Test 不动。
下一次模型改进可以预先固定一次 **训练期模态 dropout** 对照，重点看灰图时 class-0 能否恢复，
并同时报告 clean、两侧缺失输入和既有扰动条件，防止用某个噪声条件上的偶然涨分选模型。
它需要恢复 Train 的原始文本/图片缓存，并生成与推理条件一致的缺失模态 embedding；
不能直接拿零向量当 `[NO_TEXT]` 或灰图特征，也不能把文字组微调模型未经记录地换进已有头。
本轮尚未训练该候选，也不保证有效。此前已扫描过的容量/正则化配置无需再大范围重复。

English summary: the frozen fusion baseline loses much less Macro-F1 than the frozen text-only MLP under synthetic character corruption. However, at 20% substitution it flips 21.1% of predictions and loses 7.9 percentage points of accuracy, while clean fusion remains below the image-only MLP. Aggregate Macro-F1 stability masks a shift toward class 0. This is an audited validation stress test, not a new model improvement or a result for the text team's fine-tuned model.
