# Text baseline: locked-environment comparison / 锁环境训练对照

日期：2026-10-21（America/Los_Angeles）。执行方式：Agent 按用户指令进行训练、检查和记录；人工案例判断与最终提交审阅待完成。

## 结论

在 `csci566-text-lock` Conda 环境中，使用 macOS 适用的全部 **53 项锁定依赖**、原始模型代码和配置，完成了 MPS 训练 3 轮、checkpoint 重载和 699 条 Validation 评估。最佳轮为第 3 轮，Macro-F1 为 **0.4824146331**。

该分数与第一次原环境运行相同，**699 条预测类别也全部相同**；概率存在小差异。锁版本后与队友参考预测仍有 66 条不同，因此这次对照没有支持“现有依赖版本差异是双方分类结果差异的主要原因”的解释。这个结果也不等于证明差异一定来自 MPS；队友原始设备、实际环境和数据/模型哈希仍未完整确认。

## 对照条件

- 基础提交：`f59b0938e9479365df1f5d1b76f5cca15beadf13`；工作分支 `text-second-member-review`。
- Python 3.12.4，原生 arm64，macOS 14.8.9，设备 MPS；训练及重载评估日志均确认 `Using device: mps`。
- 解释器：`/opt/anaconda3/envs/csci566-text-lock/bin/python`；禁用用户级包，未启用自动 CPU fallback。
- 固定 DistilBERT revision、完整微调、batch 16、max length 128、seed 42、3 epochs、学习率 `1e-5`、weight decay `0.01`、阈值 0.5，全部与前两次一致。
- `requirements-lock.txt` 中适用于 macOS 的 53 项版本在启动时再次逐项核验；训练前后新旧环境的完整 `pip freeze` 均保持不变。
- 原始训练、评估和 Dataset 源码未修改；源码、配置、原始数据和参考文件哈希与第一次一致。
- 使用独立 workspace，源码、配置、脚本和数据均链接到原始位置。前两次模型与结果的文件哈希在运行后保持不变。

环境安装与版本列表见 [conda_lock_environment.md](conda_lock_environment.md)。本次实际运行环境和输入哈希见 [environment.json](locked_environment_20261021/environment.json)。

## 模型输入是否受版本变化影响

正式训练前，在两个独立进程中，分别使用原环境和锁环境的原始 `MemeTextDataset`、固定 tokenizer revision 和实际 `__getitem__`，逐条处理完整 Train 5,593 条及 Validation 699 条。仅使用 CPU 分词，不进行模型训练，独立进程不会消耗随后训练进程的随机状态。

两套环境的以下哈希全部相同：

- Dataset 处理后的文字（包括缺失文字替换）。
- 每条样本的 `input_ids`、`attention_mask`、标签和样本 ID 顺序。
- 两边 tokenizer 均为 `BertTokenizer`，`is_fast=true`，最大长度 128。

因此可以排除“这次 pandas / tokenizers 等版本变化，使这份 Train / Validation 的实际模型输入不同”这一解释。该结论只针对这份数据和这些设置，不代表两个 tokenizer 版本对任意输入都相同。

完整指纹：[inputs_base.json](locked_environment_20261021/inputs_base.json)、[inputs_locked.json](locked_environment_20261021/inputs_locked.json)。

## 四份结果汇总

| 运行 | Macro-F1 | Accuracy | Class 0 F1 | Class 1 F1 | 最佳 epoch |
|---|---:|---:|---:|---:|---:|
| 队友参考 | 0.482030 | 0.586552 | 0.249351 | 0.714709 | 3 |
| 原环境第一次 MPS | 0.482415 | 0.615165 | 0.220290 | 0.744539 | 3 |
| 原环境第二次 MPS | 0.483330 | 0.616595 | 0.220930 | 0.745731 | 3 |
| **锁环境 MPS** | **0.482415** | **0.615165** | **0.220290** | **0.744539** | **3** |

三次本地运行均使用同一 seed，不能当作三个独立 seed 的性能实验，也不能由此认定某个环境显著更优。

| 锁环境与谁对照 | Macro-F1 差（锁环境减对照） | 分类不同条数 / 699 | 概率绝对差均值 | 概率绝对差最大值 |
|---|---:|---:|---:|---:|
| 队友参考 | +0.000384916 | 66 | 0.051389546 | 0.204084247 |
| 原环境第一次 | 0 | **0** | 0.000062942 | 0.000442386 |
| 原环境第二次 | −0.000915758 | 1 | 0.001395883 | 0.011273444 |

锁环境与原环境第一次的所有分类指标相同，原因是每个样本的预测类别都相同；概率并非完全相同。新 checkpoint 仍单独保存，不能将相同分类结果当作参数逐位一致的证明。

对队友参考的绝对 Macro-F1 差为 **0.000384916 < 0.01**，满足共同决策 D11（`affects=all`）的书面复现标准。但 class 0 仍明显偏弱：锁环境的 161 条真实 class 0 中仅 38 条判对，recall 为 0.2360，未解决该问题。

## 锁环境逐轮结果

| Epoch | Train loss | Validation loss | Macro-F1 | Accuracy |
|---|---:|---:|---:|---:|
| 1 | 0.696290 | 0.700456 | 0.431707 | 0.759657 |
| 2 | 0.683302 | 0.710152 | 0.379167 | 0.381974 |
| 3（最佳） | 0.639800 | 0.788183 | 0.482415 | 0.615165 |

训练循环耗时 **264.19 秒**。Train loss 下降、Validation loss 上升，Macro-F1 先降后升，延续前两次趋势。这仍是需要进一步分析的泛化/过拟合现象，没有在本次实验中测试改善方法。

混淆矩阵（行真实类别、列预测类别）为 `[[38,123],[146,392]]`：

![锁环境 Validation 混淆矩阵](locked_environment_20261021/confusion_matrix_validation.png)

## 验证与证据

- 共享预测检查器通过，699 条唯一 ID 和真实标签与本地 Validation 元数据一致，概率合法且分类符合 0.5 阈值。
- 用 Python 标准库独立重算两类 precision / recall / F1、Macro-F1、Accuracy 和混淆矩阵，与新指标文件一致。
- 独立评估脚本重载新 checkpoint 后的 Macro-F1、Accuracy、Validation loss 与最佳轮日志一致。
- 源码、数据及前两次输出保持原样，未生成 Test 预测或模型分数。

结果目录：[locked_environment_20261021/](locked_environment_20261021/)。

- [逐条预测](locked_environment_20261021/predictions_validation.csv)
- [训练日志](locked_environment_20261021/training_log.csv)
- [指标](locked_environment_20261021/metrics_validation.json)
- [完整比较与 checkpoint 哈希](locked_environment_20261021/comparison.json)
- [各阶段退出码和命令](locked_environment_20261021/run_status.json)
- [完整依赖快照](locked_environment_20261021/pip_freeze.txt)

大型 checkpoint 和完整 stdout 日志保存在本地忽略目录 `outputs/text/locked_environment_20261021/`；本报告旁保留可供审阅的小型结果文件。

## 可以得出与尚不能得出的判断

**已有证据支持：**原配置可以在两个依赖环境上完成训练评估；趋势一致；锁环境达到团队的 Macro-F1 容差标准；这份数据的分词输入完全一致；本次锁环境没有消除与队友的逐样本分类差异。

**尚不能确定：**双方差异具体来自哪个环节，或是否主要与设备后端有关。锁环境仅运行一次，且原来的 Framework Python 与 Conda Python 的发行版及原生库也可能不同。不能把本次对照当作某个单一依赖的因果实验。

若要继续定位，优先补齐队友实际环境、设备、数据和 checkpoint 记录，然后用同一 checkpoint 与同一输入分离比较推理差异及训练轨迹差异。人工错例复核、完整代码审查、调参、多 seed 及 Test 最终评分仍未进行。
