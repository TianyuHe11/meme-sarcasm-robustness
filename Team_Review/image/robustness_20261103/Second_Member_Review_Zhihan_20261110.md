# Second-member review: Zhihan Zhu, 2026-11-10 / 第二位成员复查

Numerical reproduction **passed** for PR #4, reviewed commit `35b550b24237042582fd42a300a3f28a8d8fdac7`. No blocking pipeline defect was found in the tested run. The preview-checklist wording note below remains a nonblocking review comment. Protocol confirmation by the image and multimodal groups remains pending; this review does not freeze the protocol or merge the PR.

PR #4 的数值复现**通过**，检查版本为 `35b550b24237042582fd42a300a3f28a8d8fdac7`。本次运行未发现阻断流程的问题；下方预览检查表措辞建议作为非阻断复查意见保留。图片组和多模态组的协议确认仍待完成，本次复查不冻结协议、不合并 PR。

## Reviewer and environment / 复查人和环境

- Reviewer / 复查人：**Zhihan Zhu**, with Codex assistance / Codex 辅助。
- Program execution and the initial code/image checks were performed with Codex on Zhihan's machine. Zhihan subsequently personally confirmed all six previews and all eight cases in the complete bilingual reader, reporting no other issues. The original case-review attribution is unchanged.
- 程序执行与最初的代码、图片检查由 Codex 在 Zhihan 的电脑上完成。随后 Zhihan 本人确认已检查 6 张预览和 8 个完整双语案例，均无其他问题。原案例表的人工复核来源记录未改。
- Date / 日期：2026-11-10 (America/Los_Angeles).
- Windows 10 build 19045; Intel Core i7-12700K; **CPU inference, 8 threads**, batch size 32. No CUDA/MPS substitution was added to the evaluator. Full evaluation took 155.8 seconds.
- Windows 10 build 19045，Intel Core i7-12700K，**CPU 推理、8 线程**、batch size 32。未修改评估器以启用 CUDA/MPS；完整评估耗时 155.8 秒。
- Python 3.12.14; torch 2.11.0+cu128 (CPU used); torchvision 0.26.0+cu128; Transformers 5.18.0. Existing pinned CLIP files were loaded offline.
- Python 3.12.14、torch 2.11.0+cu128（实际用 CPU）、torchvision 0.26.0+cu128、Transformers 5.18.0；离线使用已有固定版本 CLIP 文件。

## Results / 结果

| Check / 检查 | Observed result / 实际结果 |
|---|---|
| Regression tests / 回归测试 | 23 passed: 7 visual + 16 safety / 23 项通过：7 项视觉、16 项安全 |
| Dependency consistency / 依赖 | `pip check` passed / 通过 |
| Reference summary / 原始结果再汇总 | 24 files validated, 699 rows each; aggregate content identical after LF/CRLF normalization / 24 份各 699 行通过，换行归一后汇总内容一致 |
| Fresh evaluation / 重新评估 | Complete 699 × 8 conditions × 3 seeds, with 8 freshly encoded feature tensors / 完整 699 样本、8 条件、3 种子，重新生成 8 份特征 |
| Official comparison / 原比较脚本 | **COMPARISON OK**, 24 pairs; zero predicted-label disagreements and zero Macro-F1 difference / 24 组全部通过，标签分歧和 Macro-F1 差均为零 |
| Probability difference / 概率差 | Maximum absolute difference **1.156330109e-05**, expected cross-device float32 variation / 最大绝对差，属跨设备 float32 数值差异 |
| Source identity / 数据与处理一致性 | All 699 image/text hashes, protocol fingerprint, processor fingerprint and encoder revision match / 699 条图文哈希、协议、处理器及编码器版本一致 |
| Sampling uncertainty / 不确定性分析 | Original bootstrap/permutation tables reproduced within 1e-12 / 原 bootstrap 与置换分析表格在 1e-12 内重现 |
| Preview inputs / 预览输入 | All 48 image tiles match within one uint8 intensity step; sheet text rendering is not required to be byte-identical / 48 个图片块最大差为 1 个 8 位灰度级，不要求整张图排版字节相同 |
| Eight cases / 8 个案例 | 24 seed-level records match source predictions; correct on clean and wrong after perturbation for all seeds; no overlap with the previous 32 cases / 24 条记录一致，各种子均 clean 正确、扰动错误，与旧 32 例不重复 |
| Case images / 案例图片 | Original pixels match dataset; clean pixels exact; 7 perturbed images exact, sigma-4 text example differs by 1 intensity step in 3 channel values / 原图和 clean 一致，7 张扰动图一致，强模糊文字图仅 3 个通道值差 1 灰度级 |

The clean Macro-F1 values are 0.526579, 0.530247 and 0.532770 for seeds 42, 43 and 44. No model was trained, no threshold was tuned, and no Test images were scored. Original tracked code and evidence were unchanged during execution.

seed 42、43、44 的 clean Macro-F1 分别为 0.526579、0.530247、0.532770。本次未训练、未调阈值、未评分 Test。执行期间原有跟踪代码与证据未改动。

## Image observations / 图片观察

The eight original/clean/perturbed triplets were inspected with Codex. Their descriptions separate crop loss from new perturbation and avoid claiming an isolated causal feature. In particular, 000325 loses caption content before blur, 000028 loses most captions during clean cropping, 000297's added block covers the face rather than the lower caption, and 000058 directly loses lower-caption pixels. The existing explanations for 000267, 000421, 000546 and 000696 are also consistent with the displayed images. Dataset labels were retained; this review does not relabel samples.

Codex 已查看 8 组原图/clean/扰动图。现有说明区分了裁剪损失与新增扰动，没有把相关性直接写成单一原因。000325 的部分文字在模糊前已被裁掉，000028 的主要标题在 clean 阶段已裁去，000297 新增遮挡集中在面部而非底部字幕，000058 则直接损伤下方字幕。000267、000421、000546、000696 的说明也与展示图片相符。保留数据集标签，本次不重新标注样本。

## Subsequent personal visual confirmation / 后续本人人工确认

Zhihan Zhu explicitly confirmed in this chat that they personally reviewed the six-sample perturbation preview sheet and all eight cases after the complete Chinese-English update, with no other issues reported. [The confirmation record](Human_Confirmation_Zhihan_20261110.json) binds this statement to the reviewed preview and reader hashes. The numerical run and the personal visual check remain separately attributed. This does not constitute joint protocol confirmation or a submitted GitHub review.

Zhihan Zhu 已在本聊天明确确认，本人检查了 6 张图片的扰动预览图，以及补齐中英对照后的全部 8 个案例，均无其他问题。[确认记录](Human_Confirmation_Zhihan_20261110.json)记录了对应图片与阅读页哈希。程序复跑与本人图片检查分别注明来源；此确认不代替两组共同确认协议或 GitHub Review 提交。

## Nonblocking notes / 非阻断备注

1. `preview/review_checklist.csv` explicitly copies a whole-sheet text-damage judgment onto each row. That must not be read as per-sample/per-condition evidence. For example, `validation_000400` at `occlusion_10` has a block at `[75,82,71,71]` and does not directly cover the visible top/bottom captions. If citing individual examples, use condition-specific observations. The measured metrics are unaffected.
2. On Windows, regenerated CSV files use CRLF; the archived tables use LF. The regenerated reference aggregate is identical after newline normalization, rather than byte-identical. For cross-platform comparisons, compare parsed values or explicitly normalize line endings.

1. `preview/review_checklist.csv` 明确把整张图的文字受损判断复制到每一行，不应解读为每张图、每个条件的证据。例如 `validation_000400` 的 10% 遮挡框为 `[75,82,71,71]`，没有直接盖住可见的上下字幕。引用具体例子时应按条件记录；该说明问题不影响指标。
2. Windows 重新生成的 CSV 使用 CRLF，存档表格使用 LF。参考汇总表是换行归一后内容一致，而非跨平台字节相同。比较时可解析数值或显式归一换行。

## Commands and evidence / 命令与证据

All commands ran from the repository root with `MEMOTION_DATA_DIR` set. `HF_HOME` pointed to the existing pinned cache; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`. The active interpreter was the existing project environment.

所有命令从仓库根目录运行，设置 `MEMOTION_DATA_DIR`，使用已有固定模型缓存及上述离线、CPU 线程设置，并使用现有项目环境。

```powershell
python -m unittest discover -s tests -v
python -m pip check
python scripts/summarize_image_robustness.py Team_Review/image/robustness_20261103/run --out outputs/image_robustness/zhihan_review_20261110/reference_report
python scripts/preview_image_perturbations.py --out outputs/image_robustness/zhihan_review_20261110/preview
python scripts/evaluate_image_robustness.py --save-features --device cpu --out outputs/image_robustness/zhihan_review_20261110/run
python scripts/compare_image_robustness_runs.py Team_Review/image/robustness_20261103/run outputs/image_robustness/zhihan_review_20261110/run
python scripts/summarize_image_robustness.py outputs/image_robustness/zhihan_review_20261110/run --out outputs/image_robustness/zhihan_review_20261110/report --existing-review Team_Review/image/manual_review/Manual_Review_English.csv
python scripts/analyze_image_robustness_uncertainty.py Team_Review/image/robustness_20261103/run --out outputs/image_robustness/zhihan_review_20261110/reference_uncertainty
```

[Machine-readable checks](Second_Member_Review_Zhihan_20261110.json) record the independent comparison and case audit. Full logs, manifests, fresh predictions and feature tensors are local under `outputs/image_robustness/zhihan_review_20261110/` (Git-ignored). A separate `PR4_Review_Evidence_Zhihan_20261110.zip` is prepared for sharing; it has not been uploaded. GitHub review publication is separate from this local record.

[机器可读检查结果](Second_Member_Review_Zhihan_20261110.json)记录独立比较与案例核验。完整日志、清单、新预测和特征在本地 `outputs/image_robustness/zhihan_review_20261110/`（Git 忽略），另已准备 `PR4_Review_Evidence_Zhihan_20261110.zip` 便于分享，尚未上传。GitHub Review 提交与此本地记录分别处理。
