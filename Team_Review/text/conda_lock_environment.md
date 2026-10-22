# Locked Conda environment / 锁版本 Conda 环境

创建日期：2026-10-21（America/Los_Angeles）。状态：**环境创建、验证及后续完整重训已完成。** 训练结果见 [locked_environment_report.md](locked_environment_report.md)。

## 使用方法

```bash
conda activate csci566-text-lock
python --version
python -m pip check
```

环境路径：`/opt/anaconda3/envs/csci566-text-lock`。解释器：`/opt/anaconda3/envs/csci566-text-lock/bin/python`。

使用原生 `osx-arm64` Python **3.12.4**，与前两次的 Python 版本一致。Conda 环境变量已设置 `PYTHONNOUSERSITE=1`，激活后自动生效，避免读取用户级 Python 包。实际激活检查确认 `site.ENABLE_USER_SITE=False`，解释器来自新环境。

## 安装依据

使用仓库未修改的 `requirements-lock.txt` 安装。其 SHA-256 为：

```text
e556bca1e9263ffa98f68e18849cadbbff734a5e1107ca3ef925ef9f69320902
```

创建与安装命令：

```bash
conda create --name csci566-text-lock --platform osx-arm64 --no-default-packages python=3.12.4 pip -y
conda env config vars set --name csci566-text-lock PYTHONNOUSERSITE=1
conda activate csci566-text-lock
python -m pip install -r requirements-lock.txt
```

锁文件中 macOS 适用的 **53 项依赖逐项匹配**，安装位置均在新 Conda 环境内。两项非 macOS 的 CUDA PyTorch / torchvision 条目按照原有平台条件跳过；没有改写锁文件或放宽版本。环境另含 Conda 创建时提供的 pip 26.2.2 和 wheel 0.48.0，二者没有在锁文件中固定。

| 主要依赖 | 已安装版本 |
|---|---|
| torch | 2.11.0 |
| torchvision | 0.26.0 |
| transformers | 5.18.0 |
| tokenizers | 0.23.2 |
| huggingface-hub | 1.33.0 |
| numpy | 2.5.2 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |

## 已完成的验证

- `pip check`：`No broken requirements found.`
- 主要机器学习依赖可导入；NumPy 到 PyTorch 的张量转换正常。
- 主环境 `/usr/local/bin/python3` 的完整 `pip freeze` 与创建新环境前的记录一致。
- 沙箱内版本/导入检查检测不到 MPS；沙箱外独立测试确认新环境 `mps_available=True`。
- 使用项目分类模型包装层与随机初始化的完整 DistilBERT，在 `mps:0` 上完成 batch 2、长度 128 的 forward、backward、有限梯度检查、AdamW 参数更新及评估 forward。未开启自动 CPU fallback。

上述 MPS 预检查使用随机初始化权重，仅用于验证设备执行。后续已复用已有 Hugging Face 模型缓存，在独立工作目录以预训练权重完成 batch 16、3 epochs 的训练和 checkpoint 重载评估，详见训练报告。

## 对照实验的解释边界

这是一份团队锁文件环境，不是经队友本人环境快照确认的个人环境。Python 的版本号与前两次相同，但 Python 发行版及原生运行库可能因 Conda 与原来的 Framework 安装方式不同而不同。后续结果应称为“锁环境对照”，不能只凭一次结果将变化归因于某个 Python 包。

环境安装阶段本身未训练；后续完整训练已单独记录。没有生成 Test 预测或修改原始模型源码。

## 证据

- [53 项版本与安装位置的逐项检查](conda_lock_setup_20261021/environment_verification.json)
- [新环境完整 pip freeze](conda_lock_setup_20261021/pip_freeze.txt)
- [沙箱外 MPS 计算检查](conda_lock_setup_20261021/mps_probe.json)

完整安装日志和 pip 安装报告保存在本地忽略目录 `outputs/text/conda_lock_setup_20261021/`。
