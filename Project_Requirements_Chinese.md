# CSCI 566——多模态 Meme 讽刺检测与鲁棒性

> **组员查看入口：** [Team_Review — 实验输出与中英文人工检查表](Team_Review/README.md)。包含原始实验、本机复现、错误分析和程序检查报告；原有文件结构保留。

## 1. 本 README 的用途

本文档规定项目第一阶段，即 **2026年9月28日至10月14日**期间的共同规则和最低交付要求。

在这一阶段，六名成员分成三个两人小组：

- **文字组：** DistilBERT 纯文字分类器
- **图片组：** CLIP ViT-B/32 纯图片分类器
- **多模态组：** 冻结的 DistilBERT 与 CLIP embedding，加上一个小型融合 MLP

在 **10月14日**，文字组和图片组各派一名成员加入多模态组。新的四人小组将继续改进和评估多模态模型。留下的两名成员继续维护单模态 baseline，并协助实现鲁棒性测试。

10月14日前的目标**不是**追求最高性能，而是基于完全相同的数据、标签、指标和输出格式，建立三个可信且可复现的 baseline pipeline。

---

## 2. 10月14日里程碑

在10月14日的团队验收中，每组必须提供：

1. 可以运行的训练脚本。
2. 可以运行的验证/评估脚本。
3. 至少一个保存在 GitHub 之外的最佳 checkpoint。
4. 使用共享评估代码计算的 Validation 指标。
5. 一张 Confusion Matrix。
6. 一份符合规定格式的预测 CSV。
7. 一份记录训练设置的配置文件。
8. 一份包含准确运行命令的小组 README。
9. 一份简短的已知问题和未完成任务列表。
10. 由组内第二名成员完成的一次成功复现实验。

### 最低可接受交付

如果某组遇到技术问题，仍然至少必须交付：

- 一个能够在完整 Train 和 Validation 数据上运行的端到端 pipeline。
- 一个简单的冻结编码器分类器。
- 一次使用随机种子 `42` 的 Validation 实验。
- Macro-F1、Accuracy、每一类的 Precision/Recall/F1，以及 Confusion Matrix。
- 一份格式正确的 Validation 预测文件。

高级调参、完整模型微调、基于 Attention 的融合以及多个随机种子实验，在10月14日前**不是必需任务**。

---

## 3. 统一数据集规范

### 3.1 数据集版本

所有小组必须使用团队整理的数据版本，该版本来源于：

- [Ahren09/MMSoc_Memotion on Hugging Face](https://huggingface.co/datasets/Ahren09/MMSoc_Memotion)
- 固定数据集 revision：[`cdb15b6`](https://huggingface.co/datasets/Ahren09/MMSoc_Memotion/tree/cdb15b6)

团队数据包：

```text
MMSoc_Memotion_exported_v1.zip
```

通过 Google Drive 分发的 ZIP 是团队唯一正式数据副本。每名成员使用前都应核对团队提供的 SHA-256 值。

### 3.2 固定数据划分

| Split | 样本数 | 用途 |
|---|---:|---|
| Train | 5,593 | 仅用于训练模型 |
| Validation | 699 | 用于选择模型和调整参数 |
| Test | 700 | 仅用于最终评估 |
| **总计** | **6,992** | |

规则：

- 不得重新进行随机划分。
- 不得在不同 split 之间移动样本。
- 不得删除样本。
- 不得使用 Test 调整参数。
- 必须使用 `sample_id` 对齐文字、图片和多模态预测结果。

### 3.3 二分类讽刺标签映射

| 原始 `sarcasm` 标签 | `sarcasm_binary` |
|---|---:|
| `not_sarcastic` | 0 |
| `general` | 1 |
| `twisted_meaning` | 1 |
| `very_twisted` | 1 |

预期总数：

| 二分类标签 | 含义 | 数量 |
|---:|---|---:|
| 0 | 不讽刺 | 1,544 |
| 1 | 讽刺 | 5,448 |
| **总计** | | **6,992** |

### 3.4 必须使用的输入字段

- 文字输入：`text_input`
- 图片输入：通过 `image_path` 解析的图片路径
- 目标标签：`sarcasm_binary`
- 唯一键：`sample_id`
- 缺失文字：`[NO_TEXT]`

在二分类阶段，不得直接使用原始四分类 `sarcasm` 列作为训练目标。

### 3.5 本地数据路径

不得将数据集路径硬编码为某一名成员的盘符。请使用环境变量或命令行参数：

```text
MEMOTION_DATA_DIR=/local/path/to/MMSoc_Memotion_exported
```

不得把数据集、图片、ZIP 文件或 Hugging Face 缓存提交到 GitHub。

---

## 4. 统一模型规范

所有小组都通过 Hugging Face `transformers` 库加载模型，确保文字、图片和多模态实现使用兼容的模型定义。

### 4.1 文字编码器

- Model ID：`distilbert/distilbert-base-uncased`
- 官方模型页面：[Hugging Face — DistilBERT Base Uncased](https://huggingface.co/distilbert/distilbert-base-uncased)
- 固定 revision：`1c4513b2eedbda136f57676a34eea67aba266e5c`
- Transformers 仓库：[huggingface/transformers](https://github.com/huggingface/transformers)
- 初始 baseline 最大文字长度：`128` tokens

示例：

```python
DISTILBERT_MODEL_ID = "distilbert/distilbert-base-uncased"
DISTILBERT_REVISION = "1c4513b2eedbda136f57676a34eea67aba266e5c"
```

### 4.2 图片编码器

- Model ID：`openai/clip-vit-base-patch32`
- 官方模型页面：[Hugging Face — CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- 固定 revision：`3d74acf`
- 官方实现：[openai/CLIP](https://github.com/openai/CLIP)
- 输入尺寸：使用官方 CLIP processor；不得自行替换其 normalization

示例：

```python
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf"
```

### 4.3 多模态 baseline

10月14日前，多模态模型应有意保持简单：

```text
text_input -> frozen DistilBERT -> text embedding
                                             \
                                              concatenate -> small MLP -> logits
                                             /
image      -> frozen CLIP vision encoder -> image embedding
```

必须完成的初始设计：

- 冻结两个预训练编码器。
- 分别提取一个文字表示和一个图片表示。
- 拼接两个向量。
- 使用一个包含一层或两层隐藏层的小型 MLP。
- 只训练融合层和分类层。
- 得到一次稳定的 Validation 结果。

10月14日前不要求：

- Cross-attention
- 基于 Transformer 的融合
- 对两个编码器进行完整微调
- 比较多种融合架构
- 大规模超参数搜索
- 最终的三随机种子实验

缩小后的任务范围使多模态组第一阶段的工作量与文字组和图片组相近。10月14日有两名新成员加入后，再进行更深入的多模态工作。

---

## 5. 统一训练与评估规则

### 5.1 初始统一设置

| 设置 | 初始规定值 |
|---|---|
| Random seed | `42` |
| 分类阈值 | `0.5` |
| 主要指标 | Macro-F1 |
| 模型选择标准 | 最佳 Validation Macro-F1 |
| Loss | Weighted Cross-Entropy |
| 使用 Test 调参 | 禁止 |
| 初始图片增强 | 除官方 CLIP 预处理外不增加其他增强 |

不同模型可以使用不同的 batch size 和 learning rate，但每一个值都必须记录在实验配置中。

### 5.2 类别不平衡

训练集标签数量：

```text
class 0: 1,226
class 1: 4,367
```

三个小组都应仅根据 Train split 计算 class weight。初始 baseline 不得同时使用 weighted loss 和 weighted sampler，也不得删除多数类别样本。

### 5.3 必须报告的指标

每次 Validation 实验都必须报告：

- Macro-F1——主要指标
- Accuracy——辅助指标
- Class 0 的 Precision、Recall 和 F1
- Class 1 的 Precision、Recall 和 F1
- Confusion Matrix
- Validation loss（如果能够获得）
- 训练用时

因为二分类标签不平衡，只报告 Accuracy 不符合要求。

---

## 6. 统一输出格式

每次实验应使用以下目录格式：

```text
outputs/
  text|image|multimodal/
    <run_id>/
      config.json
      metrics_validation.json
      predictions_validation.csv
      confusion_matrix_validation.png
      training_log.csv
      README.md
```

推荐的 `run_id`：

```text
YYYYMMDD_model_seed
```

示例：

```text
20261010_distilbert_seed42
```

### 6.1 预测 CSV 格式

所有小组必须严格使用以下列名：

```text
sample_id,true_label,predicted_label,probability_1,model_name,split,seed
```

示例：

```csv
sample_id,true_label,predicted_label,probability_1,model_name,split,seed
validation_000000,1,1,0.8412,distilbert,validation,42
```

要求：

- 每个 Validation 样本对应一行。
- Validation 文件必须正好包含699行数据。
- `probability_1` 必须表示讽刺类别 `1` 的预测概率。
- 在可行的情况下，保持原始 `sample_id` 顺序。
- 不得用行号替代 `sample_id`。

### 6.2 Metrics JSON 格式

```json
{
  "model_name": "distilbert",
  "split": "validation",
  "seed": 42,
  "threshold": 0.5,
  "macro_f1": 0.0,
  "accuracy": 0.0,
  "precision_0": 0.0,
  "recall_0": 0.0,
  "f1_0": 0.0,
  "precision_1": 0.0,
  "recall_1": 0.0,
  "f1_1": 0.0,
  "training_seconds": 0.0
}
```

Checkpoint、TensorBoard 运行记录和大型原始日志应保存在 Google Drive 或本地存储中，不得上传 GitHub。

---

## 7. 各组10月14日前的交付内容

### 7.1 文字组——两名成员

模型：

```text
text_input -> DistilBERT -> classification head -> 0/1
```

期望工作：

- 实现 CSV 和文字读取。
- 对 `text_input` 进行 tokenizer 处理，最大长度为128。
- 实现 DistilBERT 二分类器。
- 从简单分类器开始；pipeline 成功运行后，部分或完整微调均为可选任务。
- 使用 weighted cross-entropy。
- 保存 Validation 表现最好的 checkpoint。
- 生成所有规定的输出。
- 检查若干正确和错误案例。
- 由第二名组员复现主要实验。

最低交付：

> 一个完整的 DistilBERT 训练和 Validation pipeline，包含保存的 checkpoint 和格式正确的预测 CSV。

第一阶段预计工作量：**30–40团队小时**，即每人约 **15–20小时**。

### 7.2 图片组——两名成员

模型：

```text
image -> frozen CLIP ViT-B/32 vision encoder -> classification head -> 0/1
```

期望工作：

- 根据 metadata CSV 正确解析每一个 `image_path`。
- 使用官方 CLIP processor。
- 最低 baseline 冻结 vision encoder。
- 训练分类层。
- 使用 weighted cross-entropy。
- 保存 Validation 表现最好的 checkpoint。
- 生成所有规定的输出。
- 确认没有图片缺失或无法读取。
- 检查若干正确和错误案例。
- 由第二名组员复现主要实验。

最低 baseline 完成之后的可选任务：

- 解冻 CLIP vision encoder 的最后一个 block，进行一次小规模对比。

最低交付：

> 一个完整的冻结 CLIP 图片分类 pipeline，包含保存的 checkpoint 和格式正确的预测 CSV。

第一阶段预计工作量：**30–40团队小时**，即每人约 **15–20小时**。

### 7.3 多模态组——两名成员

模型：

```text
frozen DistilBERT embedding + frozen CLIP image embedding -> small MLP -> 0/1
```

期望工作：

- 使用 `sample_id` 实现联合数据读取器。
- 加载与两个单模态组完全相同的固定版本 DistilBERT 和 CLIP。
- 冻结两个编码器。
- 拼接两个 embedding。
- 只训练一个小型融合/分类 MLP。
- 使用 weighted cross-entropy。
- 保存一个最佳 Validation checkpoint。
- 生成所有规定的输出。
- 人工核对若干图片—文字—标签组合。
- 由第二名组员复现主要实验。

最低交付：

> 一个简单、完整的冻结编码器多模态 pipeline，包含一次稳定的 Validation 结果和格式正确的预测 CSV。

第一阶段预计工作量：**30–40团队小时**，即每人约 **15–20小时**。

多模态组在这一阶段不应花费大量时间开发复杂融合结构。10月14日之后，该组将增加两名成员，并拥有约十天的集中开发时间。

---

## 8. 建议工作时间表

| 日期 | 全组目标 |
|---|---|
| 9月28–30日 | 创建仓库、验证数据集、锁定接口和环境 |
| 10月1–5日 | 在小规模数据上跑通各自 pipeline；确认 loss 下降且输出文件正确 |
| 10月6–10日 | 在完整 Train 上训练，并在 Validation 上评估 |
| 10月11–13日 | 修复问题、复现实验、保存输出并记录运行命令 |
| 10月14日 | 团队验收、比较 baseline，并将两名成员转入多模态工作 |

---

## 9. GitHub 仓库规范

### 9.1 是否应该现在创建仓库？

**应该。请在未来两天内创建一个团队 private GitHub repository。** 如果等模型完成后再创建，会产生互不兼容的脚本、重复的工具代码和难以处理的合并问题。

### 9.2 推荐仓库结构

```text
meme-sarcasm-robustness/
  README.md
  requirements.txt
  requirements-lock.txt
  .gitignore
  configs/
    text_baseline.json
    image_baseline.json
    multimodal_baseline.json
  src/
    common/
      data.py
      labels.py
      metrics.py
      reproducibility.py
    text/
      train.py
      evaluate.py
      model.py
    image/
      train.py
      evaluate.py
      model.py
    multimodal/
      train.py
      evaluate.py
      model.py
  scripts/
    verify_dataset.py
    verify_predictions.py
  tests/
    test_label_mapping.py
    test_data_loading.py
  docs/
    experiment_log.md
    decisions.md
  outputs/
    .gitkeep
```

### 9.3 应提交到 GitHub 的内容

- 源代码
- 配置文件
- 小型测试脚本
- 共享指标和数据读取工具
- 文档
- 使用 `.gitkeep` 保留的空输出目录
- 仅用于测试的小型示例输出

### 9.4 不得提交的内容

- 数据集或数据集 ZIP
- 图片文件
- Hugging Face 缓存
- 模型 checkpoint 或预训练权重
- `.venv`
- API key、token 或其他凭据
- 大型 TensorBoard 日志
- 每一次实验的完整预测结果存档

建议的 `.gitignore`：

```gitignore
.venv/
__pycache__/
*.pyc
.env
data/
datasets/
hf_cache/
checkpoints/
*.pt
*.pth
*.ckpt
*.safetensors
wandb/
runs/
outputs/**
!outputs/.gitkeep
```

### 9.5 协作规则

- 保持 `main` 随时可以运行。
- 使用不同分支，例如 `text/...`、`image/...` 和 `multimodal/...`。
- 使用 Pull Request，不要把未完成工作直接合并到 `main`。
- 每个 Pull Request 至少需要一名组员检查。
- 共享工具放在 `src/common/`，不得在三个组中分别复制不同版本。
- 重要决定记录在 `docs/decisions.md`。
- 每次正式实验记录在 `docs/experiment_log.md`。

在一套环境成功验证后，生成环境锁定文件：

```powershell
python -m pip freeze > requirements-lock.txt
```

当 CUDA/PyTorch 环境兼容时，其他成员应根据相同的 lock 文件安装。PyTorch 可能需要根据不同电脑，使用 [PyTorch — Get Started](https://pytorch.org/get-started/locally/) 提供的特定命令安装，但每次实验都必须记录实际使用的 PyTorch 版本。

---

## 10. 10月14日模型比较表

在里程碑验收时填写：

| 模型 | Macro-F1 | Accuracy | F1 class 0 | F1 class 1 | 训练时间 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| Majority baseline | 待定 | 待定 | 待定 | 待定 | N/A | 待定 |
| DistilBERT text-only | 待定 | 待定 | 待定 | 待定 | 待定 | 待定 |
| CLIP image-only | 待定 | 待定 | 待定 | 待定 | 待定 | 待定 |
| DistilBERT + CLIP multimodal | 待定 | 待定 | 待定 | 待定 | 待定 | 待定 |

---

## 11. 数据集与模型引用

### 团队使用的数据集

- [Ahren09/MMSoc_Memotion — Hugging Face 数据集](https://huggingface.co/datasets/Ahren09/MMSoc_Memotion)
- [固定数据集 revision `cdb15b6`](https://huggingface.co/datasets/Ahren09/MMSoc_Memotion/tree/cdb15b6)

### Memotion 原始来源

- [Memotion 原始数据发布——Zenodo，DOI 10.5281/zenodo.3960165](https://doi.org/10.5281/zenodo.3960165)
- [SemEval-2020 Task 8 论文——ACL Anthology](https://aclanthology.org/2020.semeval-1.99/)
- [SemEval-2020 Task 8 论文——PDF](https://aclanthology.org/2020.semeval-1.99.pdf)

推荐引用：

```bibtex
@inproceedings{sharma-etal-2020-semeval,
  title = {{S}em{E}val-2020 Task 8: Memotion Analysis- the Visuo-Lingual Metaphor!},
  author = {Sharma, Chhavi and Bhageria, Deepesh and Scott, William and
            PYKL, Srinivas and Das, Amitava and Chakraborty, Tanmoy and
            Pulabaigari, Viswanath and Gamb{\"a}ck, Bj{\"o}rn},
  booktitle = {Proceedings of the Fourteenth Workshop on Semantic Evaluation},
  year = {2020},
  pages = {759--773},
  doi = {10.18653/v1/2020.semeval-1.99},
  url = {https://aclanthology.org/2020.semeval-1.99/}
}
```

### 模型与软件

- [DistilBERT Base Uncased](https://huggingface.co/distilbert/distilbert-base-uncased)
- [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [OpenAI CLIP GitHub repository](https://github.com/openai/CLIP)
- [Hugging Face Transformers GitHub repository](https://github.com/huggingface/transformers)
- [Transformers 安装文档](https://huggingface.co/docs/transformers/installation)
- [PyTorch 安装选择器](https://pytorch.org/get-started/locally/)

---

## 12. 最终共同原则

10月14日前，一致性比复杂程度更重要：

> 三个模型必须运行在完全相同的样本上，使用完全相同的二分类标签和评估规则，并生成能够直接比较的输出文件。

Baseline 稳定后，团队才能安全地开始多模态改进和鲁棒性测试，而不需要重新构建整个 pipeline。
