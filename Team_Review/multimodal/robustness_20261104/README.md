# 2026-11-04 robustness handoff / 鲁棒性交接

从这里开始阅读。[可转发中文总结](SUMMARY_中文.md) 说明今天做了什么、结果和需要组员复现/审核的事项。
本次以 `multimodal_yi` 的 `1211a6399aa4f26b60f83766022111bf6120c971` 为基础，保留已有模型/训练流程。
没有训练新模型、修改共享数据或评分 Test。新代码是评估与审计工具。

## 先读结果

1. [融合视觉评估](../../../docs/multimodal_visual_validation.md)
2. [图片 MLP 公平对照与 8 个待审核案例](../../../docs/multimodal_visual_mlp_control.md)
3. [文本协议](../../../docs/text_perturbation_protocol.md) 与 [文本鲁棒性结果](../../../docs/multimodal_text_robustness.md)
4. 本目录 `results/` 含小型对照 CSV、audit JSON、图、案例；`results_manifest.json` 记录其原始输出路径和 hash。图片案例路径已转为数据集相对路径，原始实验文件保持原样。

clean 图片 MLP 0.5459，多模态 0.5364，不能声称融合提升。
文本噪声下融合 Macro-F1 的下降相对有限，但 20% 字符替换下翻转 21.1%、Accuracy 68.2%→60.3%。
详细限制与区间见报告；协议仍 proposed_unconfirmed。

## 交接 ZIP 与 GitHub 的边界

交接文件名：`multimodal-robustness-handoff-20261104.zip`。
其顶层包含 `README.md`、`SUMMARY_中文.md`、`MANIFEST.json`、`SHA256SUMS.txt`、`repo/`、`assets/` 和 `environment/`。

- `repo/` 是本次确切提交的源码快照，带 9 个既有分类头、原始验证文本缓存、历史 clean 参考、三批完整评估输出。
- `assets/image_visual_handoff/` 是图片组原始交接内容，保留其 manifest 与校验值。
- `assets/distilbert/` 是固定 revision 的本地模型与 tokenizer，供离线重新提取扰动文本特征。
- `environment/` 记录原环境版本，**不含虚拟环境、登录凭据或安装包**。
- 不包含完整 Train/Validation/Test 数据集；需要组员自己设置共享原数据路径。
- 保留原交接中的小型预览与源码仓库已有审核图；不包含 699 张原图副本。
- 包内外校验值用于检查传输完整性；`MANIFEST.json` 记录源码 commit、输入/输出来源和逐文件 hash。外部 `.sha256` 校验整 ZIP。

ZIP 放团队云盘或直接分享，普通 Git 只保留精简核心与本目录结果，不上传完整 ZIP、模型、缓存或完整预测。
本页不伪造云盘链接；云盘尚未上传时请由负责人另行分享 ZIP。

实际 ZIP 的大小、整包 SHA256 及解压后的自测记录见 [handoff_release.json](handoff_release.json)。
ZIP 中源码对应 `036e0ad41ea5730dda1be05f5c39b06e09ec0f8d`；分支随后追加的是本次发布核验资料，评估源码保持一致。
14 项相关测试已通过；复用原 Python 环境、在 ZIP 全新解压目录运行 verify/audit/full 后，
114 组、79,686 行预测的标签/概率与全部核心指标均精确匹配参考。**这不替代组员的新环境独立复现**，后者与团队语义复核仍待完成。

## 组员从零配置

建议使用新建 Python **3.12** 环境。以下以 PowerShell 为例，在解压后的交接顶层执行；无需激活 venv：

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r repo/requirements-robustness-reproduction.txt
```

CPU 足够运行全部评估。原运行环境的 torch 是 2.11.0+cu128，但推理设备为 CPU。
官方 CPU wheel 的 Python 3.12 Windows/Linux/macOS ARM 对应版本已核对；新建环境的完整安装仍需组员独立验证。
Mac/Linux 用 `python3.12 -m venv .venv`、`.venv/bin/python`，Python 入口及参数一致。
依赖文件只固定本轮评估需要的包，不改原有训练/serving lock。首次安装需网络；资产齐备后的评估强制离线。

## 按顺序运行

先检查外部 ZIP SHA256，再解压。下面 `$data` 改为你自己的共享数据集根目录，内有 `train/validation/test/`；
不要重新划分、清洗或改标签。输出目录必须不存在，且在交接目录和数据集目录之外。

```powershell
$python = '.\.venv\Scripts\python.exe'
$data = 'D:\MemeProject\data\MMSoc_Memotion_exported'  # 换成自己的路径
& $python repo/scripts/reproduce_multimodal_handoff.py --mode verify
if ($LASTEXITCODE -ne 0) { throw 'Asset verification failed' }
& $python repo/scripts/reproduce_multimodal_handoff.py --mode audit --data $data --out D:\Meme_Review_Audit_20261104
if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
& $python repo/scripts/reproduce_multimodal_handoff.py --mode smoke --data $data --out D:\Meme_Review_Smoke_20261104
if ($LASTEXITCODE -ne 0) { throw 'Smoke failed' }
& $python repo/scripts/reproduce_multimodal_handoff.py --mode full --data $data --out D:\Meme_Review_Full_20261104
if ($LASTEXITCODE -ne 0) { throw 'Full reproduction failed' }
```

- `verify`：仅用标准库核验交接包所有文件，不需要数据集或训练依赖。
- `audit`：把参考结果复制到新的输出目录，独立重算并检查指标、ID/标签、派生文本和 hash，重新出图；不重新推理。
- `smoke`：8 条样本，跑通三个评估流程；分数不能用于报告正式效果。
- `full`：先 smoke，再重新执行 699 条全量融合视觉、图片 MLP 对照、文本/融合扰动，以及三个独立审计。
- 子进程使用同一个 Python，CPU、离线、线程数 4；不训练、不调阈值、不评分 Test。
- 无需对你已有 checkout 覆盖解压。ZIP 的 `repo/` 是独立源码快照，不含 `.git`，GitHub clone 仍正常使用。
- 如从 GitHub clone 启动入口，显式加 `--handoff-root 交接包顶层路径`；实际执行该包中经校验的 `repo/` 快照。

## 请回填复现与审核记录

请复制 [review_template.md](review_template.md)，记录机器、Python/依赖、数据/包 hash、确切命令、新输出路径、seed、clean/各扰动的验证指标，以及是否通过所有审计。
clean 与历史分数的容差是 0.01 Macro-F1；基准 clean 六个头本次均精确匹配。若跨平台结果不同，即使在容差内也请记录差值和逐样本分歧，不强行改成相同结果。
任何失败均保留日志和原始输出，不覆盖参考，不用更换 seed、阈值或数据划分来消除差异。

语义复核请明确自己检查过的样本 ID 与意见，重点看两类错误交换、OCR/附文、标签边界以及噪声可能改变含义的问题。
原先由工具整理的案例不能自动标为组员已人工确认。请确认两侧协议后，再固定下一项模型改善实验。
