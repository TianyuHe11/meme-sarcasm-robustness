# Text baseline reproduction on Apple MPS / 文字基线 MPS 复现报告

日期：2026-10-21（America/Los_Angeles）。

后续补充：已完成同环境、同 MPS、同 seed 的第二次训练，详见 [same_environment_repeat_report.md](same_environment_repeat_report.md)。本页数值继续指第一次运行；两次结果分别保留。

锁环境对照：已创建并验证 `csci566-text-lock` Conda 环境，完成 MPS 全部训练和重载评估，详见 [locked_environment_report.md](locked_environment_report.md)。其 699 条分类预测与第一次原环境运行相同，完整依赖与安装证据见 [conda_lock_environment.md](conda_lock_environment.md)。

后续进展（2026-11-05）：32 例人工案例复核已完成，详见 [manual_review_second_member.md](manual_review_second_member.md)。

执行：Agent 根据用户指令运行、核对和整理报告；人工案例判断尚未开展（指 10/21 本报告完成时）。本记录不替代组员对解释和最终提交内容的审阅。

## 结论 / Outcome

**使用原始文字模型代码和配置，完成了 3 轮 MPS 训练、最佳 checkpoint 重载以及 699 条 Validation 预测。** 最佳轮仍是第 3 轮。本次 Macro-F1 为 **0.4824146331**，队友参考值为 **0.4820297176**，相差 **+0.0003849156**。

这证明原配置的训练和评估流程在本机能够运行，并得到相近的总分。[共同决策 D11](../../docs/decisions.md) 将复现标准写为 Validation Macro-F1 绝对差不超过 **0.01**，且 `affects` 标记为 `all`；本次绝对差 **0.0003849156**，符合该书面标准。这不证明逐样本预测完全一致：两次运行有 **66 / 699** 条预测类别不同，本次 class 0 F1 也更低。

记录更正：初稿将 D11 理解为图片组专用，误写“文字组没有容差”；查核共同决策表后已修正。数值和模型运行结果未改变。

## 运行对象与设置 / Scope and settings

- 基础提交：`f59b0938e9479365df1f5d1b76f5cca15beadf13`。
- 工作分支：`text-second-member-review`。
- 使用原始 `src/train.py`、`src/evaluate.py`、`src/model.py`、`src/dataset.py`；运行前后源码、原配置、数据表及队友参考材料的 SHA-256 保持一致。
- 输入为团队数据的 Train / Validation 元数据中的 `text_input`，未重新 OCR；数据数量分别为 5,593 / 699。
- 编码器：`distilbert/distilbert-base-uncased`，固定 revision `1c4513b2eedbda136f57676a34eea67aba266e5c`，从 Hugging Face 下载对应权重。
- 完整微调：`freeze_encoder=false`；最大长度 128，batch 16，3 epochs，seed 42。
- AdamW：学习率 `1e-5`，weight decay `0.01`；训练集类别权重约为 `[2.2810, 0.6404]`。
- 每轮以 Validation Macro-F1 选择最佳 checkpoint；分类阈值始终为 0.5。
- Test 只读取元数据做完整性检查，没有训练、预测或计算 Test 模型分数。

机器可读的材料位于 [reproduction_20261021/](reproduction_20261021/)。其中的分数、预测、日志和图均来自此次新运行；上一级原始参考文件保持原样。

## 设备与环境 / Device and environment

解释器为用户指定的 `/usr/local/bin/python3`，Python 3.12.4；系统 macOS 14.8.9，arm64。

沙箱内 PyTorch 无法访问 MPS；获准在沙箱外执行后，`torch.backends.mps.is_available()` 为真。先以随机初始化、完整结构的 DistilBERT 完成 batch 2 的 forward / backward / AdamW 检查，随后本次真实预训练模型的 batch 16 训练和 checkpoint 评估也均输出 `Using device: mps`。训练类别权重的设备记录为 `mps:0`。未启用 `PYTORCH_ENABLE_MPS_FALLBACK=1`。

| 依赖 | 本次实际版本 | 仓库 lock 文件版本 |
|---|---|---|
| torch | 2.11.0 | macOS 为 2.11.0 |
| torchvision | 0.26.0 | macOS 为 0.26.0 |
| transformers | 5.18.0 | 5.18.0 |
| tokenizers | 0.23.3 | 0.23.2 |
| huggingface-hub | 2.2.0 | 1.33.0 |
| numpy | 2.3.4 | 2.5.2 |
| pandas | 2.3.3 | 3.0.6 |
| scikit-learn | 1.5.2 | 1.9.1 |
| matplotlib | 3.9.2 | 3.11.2 |

本次按用户指定的现有 Python 环境运行，不属于完整 lock 环境重建。`requirements.txt` 注释说明 lock 对应已测试的图片基线环境；Git 历史显示这两个依赖文件由 Tianyu He 于 2026-10-01 建立，文字组的两次提交未修改它们，也未附上个人的 `pip freeze` 或设备记录。因此有团队锁版本可供对照，但尚不能确认它就是队友实际原始训练环境，不能将预测差异单独归因于 MPS，或断言只是浮点误差。

环境、配置及输入哈希：[environment.json](reproduction_20261021/environment.json)。设备预检查证据：[mps_probe.json](reproduction_20261021/mps_probe.json)。阶段退出码和时间：[run_status.json](reproduction_20261021/run_status.json)。

## 每轮结果 / Training history

| Epoch | 本次 Train loss | 本次 Validation loss | 本次 Macro-F1 | 队友 Macro-F1 | 本次 Accuracy |
|---|---:|---:|---:|---:|---:|
| 1 | 0.696290 | 0.700456 | 0.431707 | 0.432169 | 0.759657 |
| 2 | 0.683303 | 0.710147 | 0.379167 | 0.350467 | 0.381974 |
| 3（最佳） | 0.639803 | 0.788174 | 0.482415 | 0.482030 | 0.615165 |

原始日志：[training_log.csv](reproduction_20261021/training_log.csv)。

训练循环耗时 **257.26 秒**。包括模型加载、初始化等在内，训练脚本阶段耗时约 **292.8 秒**；独立评估脚本约 **24.6 秒**，该时间也包含模型加载及绘图，不能当作纯推理性能基准。

Train loss 下降而 Validation loss 上升，与队友报告的过拟合疑虑相符；与此同时 Macro-F1 并非单调下降。本次仅运行一个 seed，未尝试改进配置，不能凭此确认过拟合的具体原因或推荐某种改动为有效方案。

## 重载后的结果对照 / Reloaded-checkpoint comparison

| 指标 | 队友参考 | 本次 MPS | 本次减参考 |
|---|---:|---:|---:|
| Macro-F1 | 0.482030 | 0.482415 | +0.000385 |
| Accuracy | 0.586552 | 0.615165 | +0.028612 |
| Class 0 precision | 0.214286 | 0.206522 | −0.007764 |
| Class 0 recall | 0.298137 | 0.236025 | −0.062112 |
| Class 0 F1 | 0.249351 | 0.220290 | −0.029061 |
| Class 1 precision | 0.762105 | 0.761165 | −0.000940 |
| Class 1 recall | 0.672862 | 0.728625 | +0.055762 |
| Class 1 F1 | 0.714709 | 0.744539 | +0.029831 |
| Validation loss（脚本记录） | 0.755568 | 0.788174 | +0.032606 |

完整数值：[comparison.json](reproduction_20261021/comparison.json)、[metrics_validation.json](reproduction_20261021/metrics_validation.json)。

| 真实类别 | 队友预测 0 | 队友预测 1 | 本次预测 0 | 本次预测 1 |
|---|---:|---:|---:|---:|
| 0：无讽刺（161 条） | 48 | 113 | 38 | 123 |
| 1：有讽刺（538 条） | 176 | 362 | 146 | 392 |

![本次 MPS 复现的混淆矩阵](reproduction_20261021/confusion_matrix_validation.png)

本次少判对了 10 条 class 0，多判对了 30 条 class 1。两个类别的 F1 一降一升，平均后使 Macro-F1 很接近。**总分接近不能代替对 class 0 和逐条预测的核对。**

逐样本类别相同 **633 / 699（90.56%）**，不同 66 条。两次概率绝对差的均值约 0.05139，最大约 0.20407。这些是结果差异的描述，不是改善显著性的检验，也没有证明某个依赖或设备造成了差异。

## 完成的验证 / Verification

1. 独立评估脚本实际重载新生成的 `best_model.pt`，在 MPS 上生成 699 条 Validation 预测。
2. 仓库共享预测检查器通过：唯一 ID 集合、真实标签、概率范围和 0.5 阈值分类均与本地数据一致。
3. 用 Python 标准库独立重算混淆矩阵、准确率、两类 precision / recall / F1 及 Macro-F1，与新指标文件一致，绝对容差 `1e-12` 仅用于相同结果文件的数字核对。
4. checkpoint 重载后的 Macro-F1、Accuracy 和 Validation loss 与新训练日志中最佳 epoch 的对应值一致。没有保存每轮训练评估的完整概率，因此不声称已逐条比对训练内评估与重载评估的概率。
5. 运行前后原始源码、数据和队友参考材料的哈希未变化。

验证明细及 checkpoint 哈希：[verification.json](reproduction_20261021/verification.json)。新的 699 条预测：[predictions_validation.csv](reproduction_20261021/predictions_validation.csv)。

## 重复执行的方法 / Commands

在具备可用 MPS、相同数据和相应依赖的终端，从仓库根目录运行：

```bash
export HF_HOME="$PWD/hf_cache"
export MPLBACKEND=Agg
/usr/local/bin/python3 src/verify_dataset.py
/usr/local/bin/python3 src/train.py
/usr/local/bin/python3 src/evaluate.py
/usr/local/bin/python3 -m scripts.verify_predictions outputs/text/20261008_distilbert_frozen_seed42/predictions_validation.csv --data_dir data/MMSoc_Memotion_exported
```

原始训练脚本把输出目录固定为 `outputs/text/20261008_distilbert_frozen_seed42/`，目录名虽含 `frozen`，配置实际为完整微调。本次在该目录不存在时启动。再次运行这些原命令前，应使用新的工作副本或另行归档旧输出，避免覆盖本次 checkpoint；目录名中的日期不代表本次执行日期。

本地完整日志在 `outputs/text/reproduction_20261021/`，训练 checkpoint 在上述硬编码的训练输出目录。大型 checkpoint 和下载模型缓存保留在 Git 忽略目录，不随这份报告提交；小型预测、指标、配置、日志及环境记录已复制到本报告旁的 `reproduction_20261021/`。

## 尚未完成 / Remaining work

- ~~用户对选定错例的人工复核~~（2026-11-05 已完成，见 [manual_review_second_member.md](manual_review_second_member.md)），以及对本报告结论的最终审阅。
- 训练和评估代码的完整审查；路径硬编码和输出覆盖风险已观察到，本次未修改原实验代码。
- 多 seed 或任何调参实验；第二次同环境重训和完整 lock 环境训练对照已完成，见页首补充报告。
- Test 最终评分、PR 审阅或合并。
