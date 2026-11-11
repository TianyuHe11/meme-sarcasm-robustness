# Meme Sarcasm Robustness

CSCI 566 baselines for binary meme sarcasm detection: text (DistilBERT), image (frozen CLIP ViT-B/32 + a linear head), and multimodal (frozen text/image encoders + a fusion MLP).

CSCI 566 梗图讽刺二分类项目：文字模型 DistilBERT；图片模型使用冻结的 CLIP ViT-B/32 和线性分类头；多模态模型组合文字、图片特征和融合 MLP。

## Start here / 从这里开始

| Goal / 目的 | Open / 查看 |
|---|---|
| Image results and 32 reviewed samples / 图片结果和 32 个人工检查样本 | [Team_Review/image/README.md](Team_Review/image/README.md) |
| Cached or complete image reproduction / 缓存复现或完整图片复现 | [docs/Image_Reproduction.md](docs/Image_Reproduction.md) |
| Latest clean-branch checks / 精简分支检测结果 | [docs/Image_Test_Results.md](docs/Image_Test_Results.md) |
| Three image seeds and visual robustness (blur, occlusion, gray) / 图片三种子与视觉鲁棒性 | [docs/Image_Visual_Robustness.md](docs/Image_Visual_Robustness.md), [Team_Review/image/robustness_20261103/](Team_Review/image/robustness_20261103/README.md) |
| External archives and cache download status / 云端审计资料和缓存下载状态 | [docs/Image_Cloud_Assets.md](docs/Image_Cloud_Assets.md) |
| Shared decisions and experiment history / 共同决策与实验记录 | [docs/decisions.md](docs/decisions.md), [docs/experiment_log.md](docs/experiment_log.md) |

This branch keeps one final image reference run, three small classifier heads, and the current image code. The full `image-baseline` branch remains available for historical audits. Datasets, feature tensors, downloaded encoders, and new experiment outputs stay outside Git. Google Drive archives are prepared locally; download links will be added after upload.

本分支保留一套最终图片 reference run、三个小型分类头和当前图片代码。完整 `image-baseline` 分支继续保留历史审计。数据集、特征缓存、下载的编码器和新实验输出不提交到 Git。Google Drive 资料已在本地准备，实际上传后补充下载链接。

## Status / 当前状态

Shared dataset validation and the image baseline are complete. The multimodal model and real-data forward smoke test are implemented; full multimodal caching, training, and evaluation are not yet implemented. This image branch retains the existing text and multimodal files from `main`.

共同数据验证与图片基线已完成。多模态模型和真实数据前向 smoke test 已实现，完整的多模态缓存、训练和评估尚未实现。本图片分支保留 `main` 的文字与多模态文件。

## Environment / 环境

Run every command below from the repository root. Use Python 3.12, PyTorch 2.11.0, torchvision 0.26.0, and Transformers 5.18.0. The lock file targets Windows/NVIDIA CUDA 12.8 and includes Apple Silicon platform markers. For different hardware, use its compatible PyTorch build with `requirements.txt` and record the installed versions.

以下命令均从仓库根目录运行。使用 Python 3.12、PyTorch 2.11.0、torchvision 0.26.0 和 Transformers 5.18.0。锁定依赖面向 Windows/NVIDIA CUDA 12.8，包含 Apple Silicon 平台条件。其他硬件请安装兼容的 PyTorch 和 `requirements.txt`，并记录实际版本。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip check
python -m scripts.show_environment
```

For the tested PyTorch wheel, an up-to-date NVIDIA driver is sufficient; a separate CUDA Toolkit or cuDNN installation is unnecessary.

对于已测试的 PyTorch wheel，只需要适配的 NVIDIA 驱动，无需另装 CUDA Toolkit 或 cuDNN。

## Dataset / 数据集

Obtain the team dataset separately. Its root contains `train/`, `validation/`, and `test/`, each with `metadata.csv` and the referenced images. Set `MEMOTION_DATA_DIR` in the terminal used for all commands. The code validates this data without changing it. Validation selects checkpoints; Test is reserved for the final evaluation.

数据集由组员单独获取；根目录包含 `train/`、`validation/`、`test/`，每个划分都有 `metadata.csv` 和相应图片。所有运行统一在当前终端设置 `MEMOTION_DATA_DIR`。验证程序不修改数据；Validation 用于选择 checkpoint，Test 留到最终评估。

```powershell
$env:MEMOTION_DATA_DIR = 'D:\path\to\MMSoc_Memotion_exported'
python -m scripts.verify_dataset
```

Expected / 预期：`DATASET OK`.

## Image baseline / 图片基线

Read [the image reproduction guide](docs/Image_Reproduction.md) for both cache-based and full extraction routes. The image encoder receives the original RGB meme through CLIP's official resize/center crop/normalization, including any visible text pixels. Do not deliberately mask text. `pooler_output` is 768-dimensional; the frozen encoder is followed by a 768-to-2 head, seed 42, threshold 0.5. Reference validation Macro-F1 is 0.527606 and accuracy is 0.626609.

[图片复现说明](docs/Image_Reproduction.md)包含缓存快速复现和重新提取特征两种方式。编码器接收原始 RGB 梗图，使用 CLIP 官方缩放、中心裁剪与归一化，包含图中可见的文字像素；不故意遮挡文字。使用 768 维 `pooler_output` 和 768 到 2 的分类头，seed 42、阈值 0.5。最终 reference run 的 Validation Macro-F1 为 0.527606，准确率为 0.626609。

## Multimodal smoke test / 多模态 smoke test

The existing smoke test uses the pinned public text revision `1c4513b2eedbda136f57676a34eea67aba266e5c` and image revision `3d74acf`. Its first run downloads the encoders locally. See [src/multimodal/README.md](src/multimodal/README.md).

现有 smoke test 使用固定文字模型 revision `1c4513b2eedbda136f57676a34eea67aba266e5c` 和图片 revision `3d74acf`。首次运行会在本地下载编码器。详见 [src/multimodal/README.md](src/multimodal/README.md)。

```powershell
python -m src.multimodal.smoke_test --batch_size 2
```

Expected / 预期：text `(2, 768)`, image `(2, 768)`, fused `(2, 1536)`, logits `(2, 2)`; `MULTIMODAL SMOKE TEST OK`.
