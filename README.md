# Meme Sarcasm Robustness / 梗图讽刺检测与鲁棒性

CSCI 566 小组项目：文本组使用 DistilBERT，图片组使用 CLIP ViT-B/32，多模态组融合冻结的文本与图片特征。

CSCI 566 team project: DistilBERT for text, CLIP ViT-B/32 for images, and a small MLP combining frozen text and image features for the multimodal baseline.

## 从哪里开始 / Where to start

先查看 [Team_Review/README.md](Team_Review/README.md)：这里集中提供中英文人工检查表、四组绿框图、实验结果和代码修复证据。按样本编号对照表格和图片。

Start with [Team_Review/README.md](Team_Review/README.md) for the Chinese/English manual checklists, four green-box grids, experiment results and code-fix evidence. Match the tables and images by sample ID.

| 目的 / Purpose | 入口 / Entry |
|---|---|
| 查看图片组当前状态 / Image-group status | [英文摘要 / English overview](Team_Review/documentation/Current_Status_English.md) |
| 查看人工检查 / Manual review | [English CSV](Team_Review/manual_review/Manual_Review_English.csv), [中文 CSV](Team_Review/manual_review/Manual_Review_Chinese.csv), [图片 / Images](Team_Review/manual_review/images/) |
| 运行图片基线 / Run the image baseline | [复现步骤 / Reproduction steps](docs/Image_Reproduction.md), [实现说明 / Implementation guide](src/image/README.md) |
| 查看四项修复 / Review the four fixes | [修复报告 / Fix report](Team_Review/code_fixes/Code_Fixes_Verification.md), [回归测试 / Regression tests](tests/test_image_pipeline_safety.py) |
| 查看实验记录 / Experiment history | [实验日志 / Experiment log](docs/experiment_log.md), [已归档结果 / Archived results](outputs/image/) |
| 对接多模态 / Multimodal integration | [接口说明 / Interface guide](docs/Multimodal_Interface_English.md), [多模态代码 / Multimodal source guide](src/multimodal/README.md) |
| 查看阶段要求 / Milestone requirements | [项目要求（中文）/ Project requirements, Chinese](Project_Requirements_Chinese.md) |

## 程序与当前状态 / Pipeline and current status

图片基线的输入是完整梗图，使用官方 CLIP 预处理（缩放、中心裁剪、归一化），由冻结的编码器提取 768 维特征，再训练线性分类层预测讽刺概率。阈值固定为 0.5；0 为无讽刺，1 为有讽刺。图片自带文字保留，不另外输入 OCR 或文字字段。

The image baseline applies the official CLIP processor (resize, center crop, normalization) to each meme, extracts frozen 768-dimensional features, and trains a linear head to predict sarcasm. The threshold is 0.5: 0 means non-sarcastic and 1 means sarcastic. Printed captions remain part of the image; no OCR output or separate text field is supplied.

```text
图片 / Meme image
  -> 官方预处理 / Official CLIP processor
  -> 冻结编码器 / Frozen CLIP ViT-B/32
  -> 缓存特征 / Cached 768-d pooler_output
  -> 线性分类层 / Linear head 768 -> 2
  -> 讽刺概率与标签 / Sarcasm probability and label
```

| 项目 / Item | 状态 / Status |
|---|---|
| 共享数据完整性 / Shared dataset integrity | 已检查 / Checked |
| 图片基线与独立复现 / Image baseline and independent reproduction | 已完成 / Complete |
| 四项图片流水线修复 / Four image-pipeline fixes | 已验证 / Verified |
| 人工检查 / Manual review | 32 个选定 Validation 样本；检查人 Zhihan Zhu / 32 selected Validation samples; reviewer Zhihan Zhu |
| 多模态编码器与前向 smoke test / Multimodal encoders and forward smoke test | 保留已有实现与记录 / Existing implementation and records retained |
| 完整多模态缓存、训练和评估 / Full multimodal caching, training and evaluation | 尚未实现 / Not yet implemented |
| Test 评分 / Test scoring | 本次记录未评分，留给最终评估 / Not scored by the recorded runs; reserved for final evaluation |

| Validation 实验 / Validation run | Macro-F1 | 准确率 / Accuracy |
|---|---:|---:|
| 原始图片基线（Yuxiang）/ Original image baseline (Yuxiang) | 0.526579 | 0.625179 |
| Zhihan 独立复现 / Zhihan's independent reproduction | 0.527606 | 0.626609 |
| 四项修复后的完整运行 / Full run after the four fixes | 0.527606 | 0.626609 |

均在 699 个 Validation 样本上评估，seed 为 42。人工检查是选定案例的解释，不用于修改数据标签或估计总体错误率；绿框表示近似裁剪范围，裁剪是否造成误判仍需对照实验。

All image results use 699 Validation samples and seed 42. Manual review explains selected cases without changing dataset labels or estimating the overall error rate. Green boxes approximate the crop; causal crop effects require a controlled comparison.

## 固定接口 / Fixed interfaces

| 项目 / Item | 值 / Value |
|---|---|
| Python | 3.12 |
| PyTorch / torchvision / Transformers | 2.11.0 / 0.26.0 / 5.18.0 |
| 文本模型 / Text model | `distilbert/distilbert-base-uncased` |
| 文本版本 / Text revision | `1c4513b2eedbda136f57676a34eea67aba266e5c` |
| 文本特征 / Text feature | `last_hidden_state` 的首 token，768 维 / first token of `last_hidden_state`, 768-d |
| 图片模型 / Image model | `openai/clip-vit-base-patch32` |
| 图片版本 / Image revision | `3d74acf` |
| 图片特征 / Image feature | vision `pooler_output`, 768-d |
| 多模态特征 / Multimodal feature | 分别 L2 归一化后拼接，1536 维 / separately L2-normalized features concatenated to 1536-d |
| Seed / 主指标 / Primary metric | 42 / Validation Macro-F1 |

图片缓存本身不做额外 L2 归一化；现有多模态代码在融合前分别归一化两种特征。共享决策 D13 与多模态代码保留在本仓库中。

The image cache has no additional L2 normalization. The existing multimodal code separately normalizes both representations before fusion. Shared decision D13 and the multimodal implementation are retained.

## 环境与数据 / Environment and dataset

在 Windows PowerShell 中克隆仓库并安装依赖。已有克隆时直接进入仓库目录。

Clone and install dependencies in Windows PowerShell. If already cloned, start in the repository directory.

```powershell
git clone https://github.com/TianyuHe11/meme-sarcasm-robustness.git
cd meme-sarcasm-robustness
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
$env:MEMOTION_DATA_DIR = 'C:/path/to/team_dataset'
python -m scripts.verify_dataset
```

数据目录应包含 `train/`、`validation/`、`test/`，各自含 `metadata.csv` 和图片；验证成功应显示 `DATASET OK`。数据路径每次打开终端都需设置，也可通过 Windows 用户环境变量保存。

The dataset root must contain `train/`, `validation/` and `test/`, each with `metadata.csv` and images. Successful validation prints `DATASET OK`. Set the path in each terminal or save it as a Windows user environment variable.

锁定依赖对应测试过的 Windows/NVIDIA CUDA 12.8 环境。其他硬件请先安装适合的 PyTorch，再按照 `requirements.txt` 安装其余依赖，并记录版本；无需为 PyTorch wheel 另装 CUDA Toolkit 或 cuDNN。仓库保留组员的 Mac 复现记录，本次修复验证在 Windows/RTX 3080 上完成。

The lock file reflects the tested Windows/NVIDIA CUDA 12.8 environment. For other hardware, install the matching PyTorch build and then `requirements.txt`, recording actual versions. The PyTorch wheel does not require a separate CUDA Toolkit or cuDNN installation. The existing teammate's Mac reproduction record is retained; this fix verification ran on Windows/RTX 3080.

PowerShell 无法激活环境时，可直接使用 `.\.venv\Scripts\python.exe`。macOS/Linux 使用 `source .venv/bin/activate` 与 `export MEMOTION_DATA_DIR=/path/to/team_dataset`。

If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` directly. On macOS/Linux, use `source .venv/bin/activate` and `export MEMOTION_DATA_DIR=/path/to/team_dataset`.

## 图片复现与测试 / Image reproduction and tests

详细步骤见 [图片复现指南](docs/Image_Reproduction.md)。每次训练选用新的实验名；每次提取选用新的缓存目录。已有正式缓存可以复用，限量 smoke 缓存不能用于正式训练或评估。

See [the image reproduction guide](docs/Image_Reproduction.md). Choose a new experiment ID for each training run and a new destination for feature extraction. Complete caches can be reused; limited smoke caches cannot be used for formal training or evaluation.

```powershell
python -m unittest discover -s tests -v
python -m src.image.extract_features --splits train validation --out_dir features/YOUR_NEW_CACHE
python -m src.image.train --features_dir features/YOUR_NEW_CACHE --run_id YOUR_NEW_RUN_ID
python -m src.image.evaluate --run_id YOUR_NEW_RUN_ID --features_dir features/YOUR_NEW_CACHE
python -m scripts.verify_reproduction --reference_metrics outputs/image/20261001_clip_vitb32_seed42/metrics_validation.json --candidate_metrics outputs/image/YOUR_NEW_RUN_ID/metrics_validation.json
```

超出 0.01 Macro-F1 容差时，复现检查返回非零退出码。分类层 checkpoint 已保留，CLIP 预训练权重与特征缓存另行获取。Test 用于最终评分。

Reproduction checks exit nonzero outside the 0.01 Macro-F1 tolerance. Classifier-head checkpoints are included; pretrained CLIP weights and cached features are obtained separately. Reserve Test for final scoring.

## 多模态 smoke test / Multimodal smoke test

设置数据路径后，从仓库根目录运行以下命令。首次运行会下载固定版本的文本与图片编码器；只检查前向接口，不训练模型。

From the repository root with the dataset path set, run the following command. The first run downloads the pinned text and image encoders. This checks the forward interface without training.

```powershell
python -m src.multimodal.smoke_test --batch_size 2
```

预期输出 / Expected output:

```text
text_features: (2, 768)
image_features: (2, 768)
fused_features: (2, 1536)
logits: (2, 2)
MULTIMODAL SMOKE TEST OK
```

## 仓库文件与本地文件 / Versioned and local files

代码、配置、依赖说明、测试、人工检查与精选实验快照纳入版本管理。原始基线与两次 Zhihan 运行的 checkpoint 仅包含约 8.6 KB 的分类层。

Code, configuration, dependencies, tests, manual reviews and selected experiment snapshots are versioned. Checkpoints for the original baseline and two Zhihan runs contain only roughly 8.6 KB classifier heads.

数据集、`.venv/`、`hf_cache/`、`features/`、ZIP、其他 checkpoint 与新生成输出保持本地。`.gitignore` 只放行已归档的三个实验目录和审查资料中的小型分类层；其他输出继续忽略。

Keep datasets, `.venv/`, `hf_cache/`, `features/`, ZIP files, other checkpoints and newly generated outputs local. `.gitignore` allow-lists only the three archived experiment directories and small review classifier heads; other outputs remain ignored.

`Image_Handoff_Manifest.csv` 记录本次整合时 Git 文件内容的 SHA-256（按 Git blob 字节计算）。`.gitattributes` 保留审查资料与归档结果的原始换行。历史审计与日志保留当时状态、日期和机器路径；当前行为以代码、复现指南和修复报告为准。

`Image_Handoff_Manifest.csv` records SHA-256 hashes of Git blob contents for this integration. `.gitattributes` preserves the original line endings of review evidence and archived results. Historical audits and logs retain their original status, dates and machine paths. Use the current code, reproduction guide and fix report for current behavior.
