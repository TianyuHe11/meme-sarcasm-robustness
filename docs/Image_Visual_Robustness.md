# Image visual robustness / 图片视觉鲁棒性

Validation only. No model was retrained for this work, no threshold was tuned, and Test was not scored. The protocol `visual_v1_proposed` stays **proposed_unconfirmed** until both the image and the multimodal group confirm it.

仅使用 Validation。没有为扰动重新训练模型，没有调阈值，没有评分 Test。协议 `visual_v1_proposed` 在图片组和多模态组共同确认前保持 **proposed_unconfirmed**。

For a quick look, open the [curated results](../Team_Review/image/robustness_20261103/README.md). 快速查看请打开[精选结果](../Team_Review/image/robustness_20261103/README.md)。

## Three formal seeds / 三个正式种子

| Seed | Run ID | Validation Macro-F1 | Accuracy | Best epoch |
|---:|---|---:|---:|---:|
| 42 | `mac_seed42_20261103_173602` | 0.526579 | 0.625179 | 7 of 30 |
| 43 | `mac_seed43_20261103_173912` | 0.530247 | 0.592275 | 9 of 30 |
| 44 | `mac_seed44_20261103_173912` | 0.532770 | 0.629471 | 30 of 30 |

Mean 0.5299, sample standard deviation 0.0031 (ddof=1). The three heads were trained on one MacBook (MPS) from one feature cache, with `configs/image_baseline.json` and only the seed changed (`configs/image_baseline_seed43.json`, `configs/image_baseline_seed44.json`). Seed 42 was retrained in this environment so that the three seeds are directly comparable. It is not the Windows reference run `20261006_code_fixes_validation_v2` (0.527606), which remains in the repository as the historical reference; the two seed-42 heads differ by 0.001 Macro-F1, inside the 0.01 tolerance (decision D11). The 2026-11-03 training commands used temporary copies of the seed configurations under `configs/mac_20261103_173912/`; the two files added here carry the same values.

均值 0.5299，样本标准差 0.0031（ddof=1）。三个分类头在同一台 MacBook（MPS）上、用同一份特征缓存训练，配置为 `configs/image_baseline.json`，只改 seed（`configs/image_baseline_seed43.json`、`configs/image_baseline_seed44.json`）。seed 42 在该环境中重新训练，使三个种子可以直接比较；它不是 Windows 参考实验 `20261006_code_fixes_validation_v2`（0.527606），后者继续作为历史参考保留。两个 seed 42 分类头相差 0.001 Macro-F1，在 0.01 容差内（决策 D11）。2026-11-03 的训练命令使用了 `configs/mac_20261103_173912/` 下的临时配置副本，本次加入的两个文件取值相同。

```bash
python -m src.image.train --config configs/image_baseline_seed43.json --features_dir features/<your cache> --run_id <new run id>
```

## Protocol / 协议

Processing order: repository `load_image` (RGB) → official CLIP shortest-edge resize to 224 (bicubic) and 224×224 center crop → perturbation on float32 RGB in [0, 1] → CLIP mean/std normalization → frozen `openai/clip-vit-base-patch32` at revision `3d74acf` (`pooler_output`, 768-d) → saved linear head. Clean uses the processor tensor unchanged; perturbations invert only the channel normalization, with no second resize and no 8-bit rounding.

处理顺序：仓库 `load_image` 转 RGB → 官方 CLIP 短边缩放到 224（bicubic）并中心裁切 224×224 → 在 float32 RGB [0, 1] 上施加扰动 → CLIP 通道归一化 → 冻结的 `openai/clip-vit-base-patch32`（revision `3d74acf`，768 维 `pooler_output`）→ 已保存的线性头。clean 直接使用 processor 的原始张量；扰动只反归一化通道，不再次缩放，也不做 8 位取整。

| Condition / 条件 | Definition / 定义 |
|---|---|
| `clean` | no perturbation / 不加扰动 |
| `blur_sigma1`, `blur_sigma2`, `blur_sigma4` | Gaussian blur, σ = 1, 2, 4 pixels at 224×224; kernel 7, 13, 25; reflect padding |
| `occlusion_10`, `occlusion_25`, `occlusion_40` | 5018, 12544, 20070 pixels replaced by RGB(128,128,128); near-square block with a partial last row where needed |
| `gray` | the whole 224×224 input is RGB(128,128,128) and is still encoded by CLIP |

The block position comes from SHA256(perturbation seed + NUL + sample ID), so it does not depend on batch order or training seed. The perturbation seed is 2026. Masks at different strengths are not nested. Gray is an operational proxy for a missing image; it is neither a zero feature vector nor removal of the image branch, and the two must not be mixed. The machine-readable protocol is `configs/robustness/visual_v1_proposed.json`; the implementation is `src/image/visual_perturbations.py`.

遮挡位置由 SHA256(扰动 seed + NUL + sample ID) 决定，与批次顺序和训练种子无关；扰动 seed 为 2026；不同强度的遮挡块不嵌套。灰图是图片缺失的操作性代理，既不是特征置零，也不是删除图片分支，二者不能混用。机器可读的协议在 `configs/robustness/visual_v1_proposed.json`，实现在 `src/image/visual_perturbations.py`。

## Run / 运行

Run from the repository root with the environment active and `MEMOTION_DATA_DIR` set (see the [root README](../README.md)). The evaluator uses MPS when available and CPU otherwise; every output directory must be new.

从仓库根目录运行，先启用环境并设置 `MEMOTION_DATA_DIR`（见[根目录 README](../README.md)）。评估脚本在有 MPS 时使用 MPS，否则使用 CPU；所有输出目录必须是新的。

```bash
python -m unittest tests.test_visual_perturbations -v            # synthetic tests, no dataset needed
python scripts/preview_image_perturbations.py                    # sample sheet for visual inspection
python scripts/evaluate_image_robustness.py --limit 8            # smoke only, never a result
python scripts/evaluate_image_robustness.py --save-features      # 699 samples x 8 conditions x 3 seeds
python scripts/summarize_image_robustness.py outputs/image_robustness/<run> --existing-review Team_Review/image/manual_review/Manual_Review_English.csv
python scripts/analyze_image_robustness_uncertainty.py outputs/image_robustness/<run> --out outputs/image_robustness/<run>_uncertainty
python scripts/compare_image_robustness_runs.py Team_Review/image/robustness_20261103/run outputs/image_robustness/<run>
```

The tables and figures can also be regenerated from the versioned predictions alone, without the dataset or the encoder:

也可以只用仓库里的预测文件重新生成表格和图，不需要数据集或编码器：

```bash
python scripts/summarize_image_robustness.py Team_Review/image/robustness_20261103/run --out outputs/image_robustness/report_check
python scripts/analyze_image_robustness_uncertainty.py Team_Review/image/robustness_20261103/run --out outputs/image_robustness/uncertainty_check
```

`evaluate_image_robustness.py`, `summarize_image_robustness.py` and `preview_image_perturbations.py` are the scripts that produced run `20261103_175607_053196_full_validation`, moved here from a local working folder. The summarizer is unchanged; the other two changed only in default paths, imports, time-zone handling and one error-handling line. The perturbation module and the protocol file are byte-identical to the versions used for the run and for the handoff to the multimodal group. `analyze_image_robustness_uncertainty.py` and `compare_image_robustness_runs.py` were added afterwards, on 2026-11-09.

`evaluate_image_robustness.py`、`summarize_image_robustness.py`、`preview_image_perturbations.py` 就是生成 `20261103_175607_053196_full_validation` 的脚本，从本地工作目录移入。汇总脚本未改动；另外两个只改了默认路径、导入方式、时区处理和一行错误处理。扰动模块和协议文件与该次运行及交给多模态组的版本逐字节相同。`analyze_image_robustness_uncertainty.py` 和 `compare_image_robustness_runs.py` 是之后在 2026-11-09 新增的。

## Results / 结果

Three training seeds, 699 validation samples, one perturbation realization (seed 2026). "Drop" is clean minus perturbed, paired within each seed. Intervals are 95% paired bootstrap intervals over the 699 samples (5,000 resamples) of the three-seed mean. AUROC and the predicted-class-0 count are supplementary; the formal metric is Macro-F1 at the fixed 0.5 threshold.

三个训练种子、699 条验证样本、一次扰动实现（seed 2026）。下降量为 clean 减扰动结果，在每个种子内配对。区间为对 699 条样本做配对 bootstrap（5,000 次）得到的三种子均值 95% 区间。AUROC 和预测为 0 的数量是补充信息，正式指标仍是固定阈值 0.5 的 Macro-F1。

| Condition / 条件 | Macro-F1, mean (seed SD) | 95% interval / 区间 | Drop / 下降量 | Drop 95% interval | AUROC (95% interval) | Predicted class 0 / 预测为 0 |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.5299 (0.0031) | 0.496 to 0.564 | 0 | - | 0.542 (0.493 to 0.592) | 241 |
| blur σ=1 | 0.5034 (0.0122) | 0.471 to 0.537 | 0.0265 | +0.002 to +0.051 | 0.519 (0.469 to 0.570) | 241 |
| blur σ=2 | 0.4599 (0.0119) | 0.427 to 0.493 | 0.0700 | +0.035 to +0.105 | 0.512 (0.462 to 0.562) | 338 |
| blur σ=4 | 0.4635 (0.0072) | 0.434 to 0.495 | 0.0663 | +0.025 to +0.107 | 0.446 (0.399 to 0.495) | 220 |
| occlusion 10% | 0.5110 (0.0126) | 0.477 to 0.546 | 0.0189 | -0.006 to +0.043 | 0.526 (0.477 to 0.575) | 277 |
| occlusion 25% | 0.4958 (0.0125) | 0.461 to 0.529 | 0.0341 | +0.005 to +0.062 | 0.534 (0.485 to 0.583) | 297 |
| occlusion 40% | 0.5109 (0.0165) | 0.477 to 0.545 | 0.0189 | -0.015 to +0.052 | 0.546 (0.498 to 0.595) | 306 |
| gray | 0.4349 (0.0000) | 0.424 to 0.444 | 0.0949 | +0.057 to +0.132 | undefined / 无定义 | 0 |

Validation has 161 class-0 and 538 class-1 samples; always predicting class 1 scores 0.4349.

Validation 有 161 条 class 0、538 条 class 1；全部预测为 1 的 Macro-F1 是 0.4349。

![Macro-F1 and AUROC with bootstrap intervals](../Team_Review/image/robustness_20261103/uncertainty/uncertainty_curves.png)

## How to read these numbers / 如何解读

1. **The seed standard deviation is not the uncertainty.** The three seeds share one validation set and one frozen feature cache, so 0.0031 only reflects training randomness of a 1,538-parameter head. Resampling the 699 validation samples gives a clean interval of 0.496 to 0.564.
2. **The image-only signal is weak.** Clean AUROC is 0.542 (0.493 to 0.592). Scoring the same predictions against shuffled labels gives a Macro-F1 of about 0.49, so clean is roughly 0.04 above chance at its own prediction rate (permutation p = 0.06, 0.004 and 0.03 for seeds 42, 43 and 44, uncorrected for checkpoint selection).
3. **Clean scores are selected on the split they are reported on.** Following decision D10, each head is the best of 30 epochs by validation Macro-F1. Across those epochs validation Macro-F1 averages 0.49 to 0.50 with a standard deviation of 0.024, and the selected epochs score 0.527 to 0.533. Perturbed conditions did not take part in that selection, so every drop in the table is biased upward by an unknown amount. Final claims should rest on Test, which was never used for selection.
4. **Most measured drops are shifts of the decision boundary, not lost ranking ability.** Under occlusion the AUROC stays at 0.526, 0.534 and 0.546, against 0.542 on clean, while the number of class-0 predictions rises from 241 to 277, 297 and 306. Blur σ=2 moves 338 samples to class 0; forcing it to predict as many class-0 samples as its own clean run gives 0.499 instead of 0.460. That forced score uses no labels and is a diagnostic only.
5. **Only blur σ=4 and gray are clear degradations.** Blur σ=4 lowers AUROC to 0.446 (0.399 to 0.495), a drop of 0.096 (0.036 to 0.156). Drop intervals for occlusion 10% and 40% include zero, and those for blur σ=1 and occlusion 25% barely exclude it, so the non-monotonic occlusion curve should be read as noise.
6. **Gray is degenerate for an image-only model.** Every sample receives the same input, hence the same prediction; all three heads predict class 1 and score exactly the always-class-1 baseline. The figure describes one point of each head's output, not a measured decline.
7. **Blur and occlusion also damage embedded text, and the center crop removes content before any perturbation.** The crop keeps about 80% of the original image area on average, and 47.5% of the validation images lose more than a fifth of their area. Effects cannot be attributed to background visual content alone.
8. **One occlusion placement per sample.** The seed standard deviation and the bootstrap interval do not cover other placements.

中文对应：

1. **种子标准差不等于不确定性。** 三个种子共用同一份验证集和同一份冻结特征，0.0031 只反映 1,538 个参数的分类头的训练随机性。对 699 条样本重采样，clean 的区间是 0.496 到 0.564。
2. **纯图片的信号很弱。** clean 的 AUROC 是 0.542（0.493 到 0.592）。用同样的预测对打乱的标签计分，Macro-F1 约 0.49，clean 只比同一预测比例下的随机水平高约 0.04（seed 42、43、44 的置换检验 p 值为 0.06、0.004、0.03，未校正 checkpoint 选择）。
3. **clean 分数是在同一划分上挑选出来的。** 按决策 D10，每个分类头取 30 个 epoch 中验证 Macro-F1 最高的一个。这 30 个 epoch 的验证 Macro-F1 平均为 0.49 到 0.50，标准差 0.024，被选中的 epoch 为 0.527 到 0.533。扰动条件没有参与这次挑选，所以表中每个下降量都偏大，偏多少未知。最终结论应以从未参与选择的 Test 为准。
4. **多数下降来自判定边界偏移，而不是排序能力下降。** 遮挡三档的 AUROC 为 0.526、0.534、0.546，clean 为 0.542；预测为 0 的数量则从 241 升到 277、297、306。blur σ=2 把 338 条样本判为 0；如果强制它预测为 0 的数量与自身 clean 相同，分数是 0.499 而不是 0.460。这个强制分数不使用标签，仅作诊断。
5. **只有 blur σ=4 和灰图是明确的退化。** blur σ=4 使 AUROC 降到 0.446（0.399 到 0.495），下降 0.096（0.036 到 0.156）。遮挡 10% 和 40% 的下降区间包含 0，blur σ=1 和遮挡 25% 勉强不含 0，因此遮挡曲线的非单调应视为噪声。
6. **灰图对纯图片模型是退化情形。** 所有样本输入相同，预测也相同；三个分类头都预测为 1，得分正好等于全猜 1 的基线。这个数字描述的是每个分类头输出的一个点，不是测出来的下降曲线。
7. **模糊和遮挡同时破坏图内文字，中心裁切在扰动之前就已去掉部分内容。** 裁切平均保留原图约 80% 的面积，47.5% 的验证图片损失超过五分之一。效果不能只归因于背景视觉内容。
8. **每个样本只有一个遮挡位置。** 种子标准差和 bootstrap 区间都不覆盖其他位置。

## Random-image replacement / 随机替换图片

Each validation image is replaced by another validation image through a fixed ring of sample IDs with no self-donors. Only behavior is reported: the prediction flips for 46.6% of samples (sample SD 2.8 points over seeds) and the mean absolute probability change is 0.209. No accuracy or F1 against the original label is reported, because replacing the image can change the meaning of the meme. For an image-only model the flip rate is close to what unrelated pairs give by construction, so it is only informative next to the fusion model's flip rate.

每张验证图片通过固定的 sample ID 环替换为另一张验证图片，不会替换成自己。只报告行为：46.6% 的样本预测翻转（三种子样本标准差 2.8 个百分点），平均绝对概率变化 0.209。不报告原标签下的准确率或 F1，因为替换图片可能改变梗图含义。对纯图片模型，这个翻转率接近无关样本配对的必然结果，只有与融合模型的翻转率并列时才有信息量。

## Failure cases / 失败案例

Eight additional cases are in [`failure_cases/`](../Team_Review/image/robustness_20261103/failure_cases/). They do not overlap with the existing 32-case review. In each, all three seeds are correct on clean and wrong after the perturbation. The initial analysis was drafted with AI assistance, a group member then reviewed every case against the images and added observations, and the wording was revised afterwards; the folder's note records these stages. The selection is purposive and cannot estimate a failure rate.

新增 8 个案例在 [`failure_cases/`](../Team_Review/image/robustness_20261103/failure_cases/)，与原有 32 例不重复。每例都是三个种子在 clean 时预测正确、扰动后预测错误。初始分析由 AI 辅助起草，之后组员逐例对照图片复核并补充观察，最后整理措辞；该目录的说明文件记录了这三个阶段。选例是有目的的，不能用来估计失败率。

## Files kept outside Git / 不进 Git 的文件

The eight re-encoded feature tensors (699×768, raw `pooler_output`, not L2-normalized), the per-sample perturbation metadata and the multimodal runner are in `multimodal-visual-handoff-20261103 3.zip` (16,382,295 bytes, SHA-256 `cfec12ac87f818a8baeef461dc4486b65fea424f1a2607cb86f25f08945d6271`). The archive is shared through the team drive; a link will be added here once it is uploaded. `run/manifest.json` in the curated folder lists the SHA-256 of every feature file.

8 份重新编码的特征（699×768，原始 `pooler_output`，未 L2 归一化）、逐样本扰动元数据和多模态运行脚本在 `multimodal-visual-handoff-20261103 3.zip` 中（16,382,295 字节，SHA-256 `cfec12ac87f818a8baeef461dc4486b65fea424f1a2607cb86f25f08945d6271`）。压缩包通过团队云盘共享，上传后在此补充链接。精选目录的 `run/manifest.json` 记录了每个特征文件的 SHA-256。

## Open items / 待完成

- Both groups confirm `visual_v1_proposed`, or agree on changes and rerun everything affected.
- The other image-group member runs a representative clean and perturbed evaluation from this page, records name and date, and reviews the pull request.
- Test evaluation waits until models and protocol are frozen.

- 两组确认 `visual_v1_proposed`，或商定修改后重跑受影响的全部结果。
- 图片组另一位成员按本页运行有代表性的 clean 和扰动评估，记录姓名和日期，并审核 PR。
- Test 评估等模型和协议冻结后再做。
