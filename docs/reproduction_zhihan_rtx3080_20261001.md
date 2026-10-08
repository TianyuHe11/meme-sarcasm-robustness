> **Documentation note, October 7:** Historical October 1 reproduction record. Its machine-specific paths and statements that the code was unchanged refer to that earlier run. Use the [current reproduction guide](../README.md) for runnable commands.

# 图片模型本机复现报告

日期：2026 年 10 月 1 日（America/Los_Angeles）<br>
执行：Zhihan Zhu 的本机，由 agent 协助执行<br>
项目目录：`D:\CSCI 566\Project\meme-sarcasm-robustness`

## 结论

组员提供的 checkpoint 已在本机重新提取的特征上完成复评；相同配置、seed 42 的独立训练也已完成。两次实验与原 Macro-F1 的差值均小于 ZIP 文档规定的 0.01，按该规则通过复现。所有原始代码、配置、组员 checkpoint 和原输出均保持与 ZIP 一致。

| 实验 | Validation Macro-F1 | Accuracy | 与原 Macro-F1 的绝对差 | 最佳轮次 |
|---|---:|---:|---:|---:|
| 组员原结果（RTX 5090，按其记录） | 0.526579 | 0.625179 | — | 7 |
| 本机加载组员 checkpoint | 0.529162 | 0.626609 | 0.002583 | 使用原第 7 轮 |
| 本机独立训练 | 0.527606 | 0.626609 | 0.001027 | 7 / 30 |
| 重新加载本机独立训练 checkpoint | 0.527606 | 0.626609 | 0.001027 | 使用本机第 7 轮 |

独立训练从随机初始化的分类层开始，没有加载组员分类器继续训练。复现通过说明这份 baseline 能在本机重现近似结果；不代表模型性能已经稳定或多随机种子实验已完成。

## 本机环境

| 项目 | 实测值 |
|---|---|
| 系统 | Windows 10，AMD64 |
| 显卡 | NVIDIA GeForce RTX 3080，10 GB |
| NVIDIA 驱动 | 617.14 |
| Python | 3.12.14 |
| torch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| transformers | 5.18.0 |
| CUDA 构建版本 | 12.8 |
| 环境位置 | 项目内 `.venv` |

`pip check`、CUDA 可用性和 GPU 矩阵乘法测试通过。已逐项核对 `requirements-lock.txt` 中适用于 Windows 的锁定依赖，无版本不符项。完整环境和实际 `pip freeze` 保存于证据目录。

## 数据与特征

- 使用本地 Train 5,593、Validation 699、Test 700 条的固定数据划分。
- 数据检查加载全部 6,992 张图片，结果为 `DATASET OK`。组员读取器允许读取截断图片，保留全部样本；这不意味着原截断文件已被修复。
- 本次只提取 Train 和 Validation 特征；没有生成 Test 特征或计算 Test 分数。
- CLIP：`openai/clip-vit-base-patch32@3d74acf`。
- 从本机 Hugging Face 缓存解析出的完整 revision：`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`。
- 使用原脚本和官方 processor，冻结编码器，读取 `vision_model(...).pooler_output`，不经过 512 维投影层，不额外做 L2 归一化。
- 官方预处理配置：resize 224、center crop 224，mean `[0.48145466,0.4578275,0.40821073]`，std `[0.26862954,0.26130258,0.27577711]`。
- 新缓存：`features/clip_vitb32_pooler_zhihan_rtx3080/train.pt` 和 `validation.pt`。
- 形状分别为 `[5593,768]` 和 `[699,768]`，float32，数值全部有限；编号、顺序和标签均与对应 CSV 一致。
- 每个向量的 L2 norm 约为 24.6–28.5，进一步确认缓存不是单位长度向量。

## 训练设置与实测时间

完全使用组员原始 `configs/image_baseline.json`：线性分类层 768→2、seed 42、batch size 64、30 轮、AdamW、学习率 0.001、weight decay 0.0001、阈值 0.5。类别权重仅由 Train 计算，为 `[2.2809951060,0.6403709640]`。

| 阶段 | 实测时间 | 计时范围 |
|---|---:|---|
| Train 特征提取 | 35.2 秒 | 模型加载后读取图片和提取特征 |
| Validation 特征提取 | 4.7 秒 | 同上 |
| 完整特征提取命令 | 67.03 秒 | 包含进程启动、模型获取/加载及特征提取 |
| 30 轮分类器训练循环 | 2.95 秒 | 已有缓存，包含每轮验证 |
| 完整独立训练命令 | 9.76 秒 | 包含进程启动、读取缓存和保存结果 |

以上不包含创建环境和下载约 2.8 GB 的 PyTorch 安装包等首次准备耗时。

## 预测差异及解释

本机加载组员 checkpoint 后，699 条验证预测中仅 1 条类别不同：

| 样本 | 真实标签 | 原 P(讽刺) | 本机 P(讽刺) | 类别变化 |
|---|---:|---:|---:|---|
| validation_000436 | 0 | 0.500130 | 0.499912 | 1 → 0 |

本机独立训练与组员原预测相比，也仅 1 条类别不同：

| 样本 | 真实标签 | 原 P(讽刺) | 本机 P(讽刺) | 类别变化 |
|---|---:|---:|---:|---|
| validation_000075 | 1 | 0.498809 | 0.500627 | 0 → 1 |

这些样本都靠近固定阈值 0.5，因此小概率变化就会改变分类结果。跨硬件数值计算差异是可能原因，但原包没有组员特征缓存，不能直接测量或完全归因。共享 checkpoint 概率与原 CSV 的平均绝对差为 0.000395，最大差为 0.005080。

独立训练混淆矩阵（行是真实 0/1，列是预测 0/1）：`[[59,102],[159,379]]`。保存后重新加载本机 checkpoint 的整份预测 CSV 与训练阶段保存的预测逐字节一致。

## 结果和证据位置

| 内容 | 相对于项目根目录的位置 |
|---|---|
| 本机独立训练结果 | `outputs/image/20261001_clip_vitb32_seed42_zhihan_rtx3080/` |
| 本机最佳 checkpoint | `checkpoints/image/20261001_clip_vitb32_seed42_zhihan_rtx3080/best.pt` |
| 组员 checkpoint 本机复评 | `outputs/reproduction/20261001_zhihan_rtx3080/checkpoint_validation/` |
| 环境、冻结依赖清单、完整对比 | `outputs/reproduction/20261001_zhihan_rtx3080/` |
| 每步标准输出、命令、UTC 起止时间、退出码 | `outputs/reproduction/20261001_zhihan_rtx3080/logs/` |
| 多模态接口待确认说明和消息草稿 | `docs/multimodal_interface_confirmation.md` |

原 ZIP SHA-256：`3f9559ba80d121ed3ca317f89636bd8a9fe21bcf529340b465fe7779033d4094`。`original_file_hashes.json` 保存原包全部文件校验值，`comparison.json` 保存独立指标复算及一致性检查。日志采用 UTC；此次执行的 UTC 日期为 10 月 2 日，对应洛杉矶当地 10 月 1 日。

## 再运行一次

环境已经安装，无需重新安装或激活全局 Python。在 PowerShell 中执行：

```powershell
Set-Location 'D:\CSCI 566\Project\meme-sarcasm-robustness'
.\scripts\reproduce_image.ps1 -RunId 'zhihan_repeat_02'
```

每次使用新的 RunId。脚本会拒绝覆盖已存在的实验结果，重新提取 Train/Validation 特征，复评组员 checkpoint，独立训练，检查预测文件并重载新 checkpoint。若本机执行策略阻止 `.ps1`，可在该次进程中执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\reproduce_image.ps1 -RunId 'zhihan_repeat_02'
```

该命令只对本次 PowerShell 进程设置执行策略，不更改系统默认策略。

本次实际执行的每条 Python 命令保存在 `logs/*.json`。模型训练和评估源代码保持原样，新增脚本仅用于记录、核对和组织复现。

## 多模态组确认进度

图片端的维度、特征位置、预处理、固定模型 revision 和 `sample_id` 对齐规则已经核实。团队尚未回复确认消息。特别需要确认文字向量汇总方式，以及是否分别做 L2 归一化再按 `[text,image]` 拼接。消息草稿位于接口说明中；本次未代发聊天消息，也未将建议写成已达成的团队决定。

## 可发给图片组的结果摘要

我在本机 RTX 3080 上完成了复现，环境为 Python 3.12.14、torch 2.11.0+cu128、torchvision 0.26.0+cu128、transformers 5.18.0。重新提取 768 维特征后，加载你给的 checkpoint 得到 val Macro-F1 0.5292；按原配置 seed 42 独立训练 30 轮，最佳仍为第 7 轮，Macro-F1 0.5276、Accuracy 0.6266。两项与原 0.5266 的差均小于约定的 0.01。独立训练的 checkpoint 重载后预测完全一致，699 行预测检查通过。没有评估 Test。完整日志、环境和新 checkpoint 已保存在独立目录。
