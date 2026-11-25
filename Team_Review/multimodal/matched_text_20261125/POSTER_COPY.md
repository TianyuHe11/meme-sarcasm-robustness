# Poster wording / 可直接用于 poster 的文案

## 建议标题 / Suggested title

**Does Fusion Help? Modality Dependence and Robustness in Meme Sarcasm Detection**

## 中文

**问题。** 在梗图讽刺检测中，融合文字和图片能否优于单模态？当某一输入受损时，模型如何变化？

**方法。** 使用冻结的 DistilBERT 和 CLIP ViT-B/32 提取 768 维特征，分别做 L2 归一化后拼接，
用 1536→512→2 的 MLP 分类；与相同隐藏层宽度的文字、图片 MLP 对照比较。
在固定的 699 条验证样本上评估 seed 42/43/44。文字扰动直接复用文字组保存的相同字符串；
图片扰动使用图片组已有的固定协议与结果。文字组 frozen-linear、fine-tuned 基线单独标明。

**发现。** Clean fusion 的平均 Macro-F1 为 0.536，文字 MLP 为 0.486，图片 MLP 为 0.546。
融合相对文字的配对差为 +0.050，95% CI [0.009, 0.092]，但相对图片的差为 −0.010，
CI [−0.037, 0.017]。在统一的 20% 字符替换下，融合为 0.514，文字 MLP 降至 0.325。
融合总体分数更稳定，但其 22.7% 的预测仍发生变化，说明相对稳定的 F1 不等于忽略文字。
在三档图片模糊下，相对文字对照的配对区间全部包含 0，尚无明确优势证据。

**贡献与边界。** 建立了可追溯的匹配输入评估与模态敏感性分析，显示融合的收益取决于对照和扰动类型，
而非始终优于单模态。区间只针对已选的验证检查点及一次扰动，未校正多重比较；Test 尚未评分。
这些结果不证明模型学到了真正的跨模态讽刺理解，也不能用来断言文字完全无用。

## English

**Question.** Does combining text and images improve meme sarcasm detection, and how do predictions change when one input is corrupted?

**Method.** We concatenate L2-normalized, frozen 768-dimensional DistilBERT and CLIP ViT-B/32 features and classify them with a 1536→512→2 MLP. Text and image MLP controls use the same hidden width. We evaluate three fixed training seeds on 699 validation examples. Text perturbations use the text team's exact saved strings; image experiments reuse the image team's fixed protocol. Formal frozen-linear and fine-tuned text references are reported separately with their available seed counts.

**Findings.** Clean fusion reaches mean macro-F1 0.536, compared with 0.486 for the text MLP and 0.546 for the image MLP. The paired fusion–text difference is +0.050 (95% CI [0.009, 0.092]), while the fusion–image difference is −0.010 (CI [−0.037, 0.017]). Under identical 20% character substitution, fusion retains 0.514 while the text MLP drops to 0.325. However, 22.7% of fusion predictions change: stable aggregate performance does not imply text independence. Under all three image-blur levels, fusion–text confidence intervals include zero.

**Contribution and limits.** Our contribution is a traceable, matched-input evaluation showing that fusion benefits depend on the comparator and corruption, rather than consistently outperforming unimodal controls. Intervals are conditional on validation-selected checkpoints and one perturbation realization, without multiplicity correction. The Test set remains unscored. We do not establish semantic cross-modal understanding or generalization to unseen corruptions.

## 讲解提醒 / Presenter notes

- 正文用 `01_clean_comparison`、`02_matched_text_noise`、`05_architecture`；若空间够，再放 `03_paired_blur_differences`。
  `04_prediction_sensitivity` 可用于回答“到底用不用文字”。数字图优先用 SVG，PNG 是高清备用。
- 图 2 中 fusion/text MLP 是三 seed 均值；正式文字模型虚线只有 seed 42。
  不把 frozen-linear 的严重下降描述为所有文字模型都崩溃。Fine-tuned text 在删字符下未出现同样趋势。
- “同样隐藏宽度”不意味着参数量相等：fusion 787,970，单模态 MLP 394,754。
- 图中原始照片里仍含印刷文字。只扰动外部 text_input 并未移除图片内的文字，因此不能把实验等同于完全移除所有语言信息。
- 图 3 中有些融合点估计高于图片或文字，但 CI 包含 0；不要从单个点估计写“显著更强”。
- 例图优先推荐 `validation_000028` 和 `validation_000029`，须由组员最后确认。
  前者是 fusion 独自符合数据标签的案例，后者是 fusion 错、单模态对的反例；均不能单独证明互补机制。
- Majority baseline 的 accuracy 约 0.770、macro-F1 约 0.435；“0.5就是随机水平”不是这里通用的 F1 判断。
- 本周是评估完善，不应说重新训练提高了 clean 性能；midterm 的旧噪声数值与本次协议不要混用。

## Poster 后到 final report

先完成组员结果复核和案例签字，固定最终实验清单与结果表。若原计划中的 modality dropout 或新模型实验仍要做，
另开有明确配置及预算的实验，记录 validation 选择依据；不要为了 poster 临时替换基线。
最后冻结模型、阈值和协议，再按团队约定进行一次 Test 评估并写入 final report。
