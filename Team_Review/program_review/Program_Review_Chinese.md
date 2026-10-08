> **Documentation note, October 7:** Historical pre-fix audit. The four reported defects were subsequently fixed and tested; see [the verified fixes](../code_fixes/Code_Fixes_Verification.md). The original audit text below is retained. Use the [current reproduction guide](../../README.md) for runnable commands.

# 程序二次检查报告

检查日期：2026-10-01（America/Los_Angeles）。范围：图片 baseline、共享数据/指标模块、复现和错误分析辅助脚本。以下四项均在隔离的 review 目录中实际触发；原实验、原缓存、原代码和组员 checkpoint 保持不变。

## 检查结论

当前完整数据上的 baseline 可以重现：重新训练 30 轮后，最佳第 7 轮，Validation Macro-F1 0.527606，Accuracy 0.626609。训练输出和 checkpoint 重载输出的预测 CSV 逐字节一致，CSV 格式检查通过。已有两份实验的所有分类指标经独立复算，与 JSON 中的六位小数一致。

发现的问题集中在实验文件保护、缓存完整性和验证失败的传播，未发现这些边界问题已经影响当前保存的完整实验结果。

## 1. [P1] 重复 run_id 会直接覆盖实验与 checkpoint

位置：src/image/train.py:73–74、126–128、134–158。

目录用 exist_ok=True 创建，后续直接写入已有文件。同一天不传 run_id，或照 README 使用既有 run_id 重新训练，会覆盖旧 checkpoint、预测和配置。中途失败还可能留下新旧文件混合的实验。

实测：在 review_partial 上先用 seed 42 训练，再用相同 run_id、seed 43 训练，两次均正常退出，checkpoint 哈希改变，原配置被替换为 seed 43。reproduce_image.ps1 自带目录保护，但直接调用 train.py 没有这项保护。

建议：训练开始前检查结果和 checkpoint 目录，已有实验默认拒绝覆盖；如需重跑，使用新 run_id，或者显式启用覆盖选项。

证据：08_same_run_overwritten.log、checks.json 的 existing_run_silently_overwritten。

## 2. [P1] --limit 测试覆盖正式缓存，训练不检查完整性

位置：src/image/extract_features.py:77、81、112；src/image/train.py:38–40、81–82。

README 的 --limit 128 示例与完整提取使用相同默认缓存路径，torch.save 会直接覆盖已有 train.pt / validation.pt。随后 load_features 不检查样本数、sample_id、标签与数据集的对应关系，也不验证编码器配置与缓存来源。因此不完整缓存仍能被当作正式训练/验证集。

实测：在隔离目录准备已有缓存文件，再运行真实 CLIP --limit 128 提取，文件被替换为 128 行。随后实际训练正常结束，输出仅含 128 条 validation 预测。当前原始缓存经检查仍为 5593/699 行，编号、顺序、标签和有限性全部正确。

建议：限量提取使用单独输出路径；训练和正式评估默认核对完整样本数、编号、标签、特征维度及缓存配置。smoke 模式应显式启用并在输出中标明。部分 split 重提取时还应保留并核对其他 split 的来源，避免重写 meta.json 后丢失原记录。

证据：06_actual_smoke_extraction.log、07_partial_training_accepted.log。

## 3. [P2] 六位小数概率可能与预测标签矛盾

位置：src/common/metrics.py:79–80；scripts/verify_predictions.py:47–50。

训练按原始概率判断 >=0.5，导出时把概率四舍五入到六位小数，检查器再按导出值判断。原始概率 0.4999997913837433 对应标签 0，导出却变成 0.500000；检查器会要求标签为 1，拒绝程序自己的输出。

实测：在一份完整、有效的 699 行预测副本中仅替换一行合法边界概率，检查器退出码 1，报告一行阈值矛盾。当前保存的实际预测没有触发此边界。

建议：CSV 保留足够精度，使原始决策和导出概率保持一致；不要仅为通过检查而重新阈值化已舍入概率，否则会改变预测与指标。

证据：05_rounded_csv_rejected.log、rounded_boundary.csv。

## 4. [P2] 复现不匹配仍返回成功，自动流程不能判断通过与否

位置：src/image/evaluate.py:73–79；scripts/reproduce_image.ps1:25–26、32–37。

evaluate 只打印 MATCH/DIFFERENT，不把超出 0.01 容差转成非零退出码。PowerShell 复现流程只检查退出码，因此发生 DIFFERENT 也会继续直到 Finished。另外独立训练结束后的重载只比较自身训练结果，没有检查独立训练与组员参考值之间的容差。

实测：只在 review_full 中把参考 Macro-F1 临时改为 0.0，然后重评同一 checkpoint，输出 DIFFERENT (>0.01)，退出码仍为 0。测试后已恢复该 review 文件的实际指标。原组员结果未修改。

建议：提供严格复现检查模式，在超出容差时返回非零退出码；复现脚本同时核对共享 checkpoint、独立训练与组员参考结果，以及独立 checkpoint 的预测一致性。

证据：04_different_exit_status.log。

## 验证范围与限制

- 20 个 Python 源文件通过 AST 语法检查。
- pip check 通过。
- 6992 张图片全部加载成功；数据划分、标签映射与预期计数检查通过。
- 当前完整 train/validation 特征的 shape、编号、标签、顺序和有限性检查通过。
- 一次完整 30 轮重训、checkpoint 重载和 699 行预测校验通过。
- 使用本地已固定 revision 的 CLIP 缓存完成 128 条 train/validation 的真实特征提取，未重新下载模型。
- 原 ZIP 中全部文件的 SHA-256 与现有文件再次核对一致。
- 没有生成 Test 特征或计算 Test 分数；没有验证 macOS/MPS 的实际运行情况。
- 当前模型验证曲线波动、少数类 F1 偏低属于后续实验问题；本次运行仍为单个 seed，不能据此证明多种子稳定性。

复查脚本和每次调用的完整日志均保存在本目录，汇总证据为 checks.json。review_partial 的结果用于触发缺陷，不能作为正式 baseline 报告；review_full 为完整重训结果。

