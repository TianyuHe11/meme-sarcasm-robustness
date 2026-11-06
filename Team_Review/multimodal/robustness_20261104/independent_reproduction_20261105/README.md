# 独立复现记录：多模态鲁棒性交接 2026-11-04（Python 3.12 新环境，2026-11-05）

本目录记录交接包 `multimodal-robustness-handoff-20261104.zip` 的组员独立复现。
任务来自 [交接中文总结](../SUMMARY_中文.md) 第 1 项“一位组员独立复现”，回填要求见 [交接 README](../README.md) 的“请回填复现与审核记录”一节。
本记录按 [review_template.md](../review_template.md) 填写，并附上命令、日志、环境、精简结果，以及与参考结果的逐项比对。
**没有训练、没有调阈值、没有评分 Test，没有修改共享数据、标签或划分，也没有覆盖参考结果**：所有新输出都写在新目录里。

## 0. 结论速览

- **verify / audit / smoke / full 全部通过**，四次的退出码都是 0。交接包自带的 14 项相关单元测试在新环境中全部通过。
- **full 在新的 Python 3.12.11 环境里重新执行了全部 114 组预测，共 79,686 行。**
  - 预测标签与参考 **0 处分歧**。
  - 以下各项与参考的差值全部为 **0**：114 组的全部指标（Macro-F1、Accuracy、两类 P/R/F1、TN/FP/FN/TP、相对 clean 的下降、文本条件的预测翻转率）、38 组三 seed 均值与样本 SD、配对 bootstrap 95% 区间、自动选出的案例 ID。
- **唯一的差异在 float32 概率的末位。**
  - 概率最大 |Δp| = 1.19e-6，47,209/79,686 行完全相等；重新提取的 DistilBERT 特征最大 |Δ| = 5.25e-6。
  - 这些差异只影响文件 hash 和概率派生的诊断量（例如平均概率变化，差 ≤ 9.7e-8），不改变任何标签，也不改变任何标签级指标。
- **699 条 ID/顺序/标签在所有输入和输出中都一致**：数据集、`sample_manifest.csv`、原文本缓存、8 个图像特征缓存、11 个新文本特征缓存，以及新旧两边的全部预测文件。
- **固定阈值 0.5 确认**：新旧两边每个预测文件都满足 `predicted_label == (probability_1 >= 0.5)`；9 个 checkpoint 配置都是 `threshold=0.5`；代码中没有阈值搜索。
- **class 0（非讽刺，161/699 条）**：所有组的 class-0 指标都与参考完全一致。
  - 灰图下融合 F1_0 = 0.0039 ± 0.0068（三个 seed 的 TN 分别是 0/0/1），图片 MLP 的 F1_0 = 0。
  - 交接中“灰图下非讽刺类识别接近失效”的结论成立。
- **交接中的主要数字全部原样复现**：
  - clean：图片 MLP 0.5459 ± 0.0108，融合 0.5364 ± 0.0067。
  - 20% 字符替换：文本 MLP 0.4862 → 0.3062，融合 0.5364 → 0.5268；融合翻转 21.1%，Accuracy 0.6819 → 0.6032。
- **共享原数据没有被修改**：复现前后 6,995 个文件逐一做 SHA256，结果一致，最后一次检查在全部步骤之后（`run_logs/18_final_integrity_log.txt`）。另外，699 张验证图片与图片组 `sample_manifest.csv` 中的 `image_sha256` 全部一致。
- **交接包没有被修改**：722 个文件全部匹配，也没有新增文件（如 `__pycache__`）。
- **ZIP 整包 SHA256 已与作者记录核对一致**：`7e64decf…e1456`，大小 320,901,184 bytes，与 GitHub `multimodal_yi` 分支（commit `dc06cd0`）中 `handoff_release.json` 的 `archive_sha256` 和 `archive_bytes` 相同。
- **复现范围说明**：这是按交接入口进行的 **重新执行**，使用相同的代码、checkpoint 和锁定依赖，不是重新实现。
  - 视觉侧 48 组（融合与图片 MLP × 8 个视觉条件）只重跑了已保存的分类头。输入是图片组预先计算的 CLIP 特征缓存和原文本缓存，没有重新做图像扰动或 CLIP 编码；交接本来就是这样设计的。
  - 文本侧 66 组重新生成了扰动文本，并重新提取了 DistilBERT 特征。

## 1. 记录（review_template.md 字段）

- **Reviewer / 日期**：`Yi Zhao` / 2026-11-05。执行时间是太平洋时间 16:04–16:30（UTC-8），即 2026-11-06 00:04–00:30 UTC；补充检查与最终完整性复查在 17:17–17:18。
- **源码 commit / ZIP SHA256**
  - commit：`036e0ad41ea5730dda1be05f5c39b06e09ec0f8d`，上游基线 `1211a6399aa4f26b60f83766022111bf6120c971`，均取自 `MANIFEST.json`。
  - ZIP SHA256：`7e64decf4e2e5f0f130f0ae44f51808e8f6e15032385afc5760a24e15e6e1456`，大小 320,901,184 bytes。
  - 这两个值与作者在 GitHub `multimodal_yi` 分支（commit `dc06cd0`）中提交的 `Team_Review/multimodal/robustness_20261104/handoff_release.json`（`archive_sha256` 与 `archive_bytes`）完全一致。
  - 说明：ZIP 旁边没有 `.sha256` 文件，所以 hash 是在解压之后计算、事后与上述 json 核对的；verify 在 hash 计算之后才运行。见 §8-1。
- **操作系统 / CPU / Python / torch / transformers**
  - 系统与 CPU：Windows 11 Pro 10.0.26200；AMD Ryzen 7 5800H，8 核 16 线程，torch CPU capability = AVX2；内存 15.9 GB。
  - Python：CPython **3.12.11**，由 uv 管理的全新 venv。
  - torch：**2.11.0+cpu**（MKL 2025.3、oneDNN 3.10.2），全部推理在 CPU 上完成。本机的 RTX 3060 Laptop GPU 没有使用。
  - transformers：**5.18.0**。
- **完整依赖记录路径**：`environment/` 目录下的以下文件。
  - `pip_freeze.txt`
  - `environment_capture.json`：含 `torch.__config__.show()` 与 parallel_info。
  - `pip_check.txt`：无冲突。
  - `versions_vs_reference.csv`：与参考环境逐包对照。
  - `machine.json`
- **原始 validation metadata SHA256**：`bd4f211eefaf5af8ea49c7b815bad5eae469f4e27d6d9d967121d7b9c875414c`，与 `MANIFEST.json` 一致，数据未修改。其余数据 hash：
  - train `metadata.csv`：`dbb4908d159e0560c97cd5670e6f8a4870d6f8e4dce2ec018169f9acf85cc0b9`
  - test `metadata.csv`：`64943eb343381fd4fc326e1028d3a4e5da7fdef82f646ded203787ee4100f165`（只计算了 hash，并检查其 `sample_id` 与 validation 没有重叠；没有用于任何评估或评分）
  - 数据 ZIP `MMSoc_Memotion_exported.zip`：`9d019fb4b7a7427cd23154916c79075d372602bc8e83b8237af271a579ae330c`
  - 解压后 6,995 个文件的 tree digest，复现前后都是 `701f958c50cb5e3617b4d0bd3cbca6fa326c9a1765405321bc42391bb2145b4a`，见 `comparison/dataset_unchanged_before_after.json`。最终复查也一致（`run_logs/18_…`）。
  - 699 张验证图片与图片组 `sample_manifest.csv` 中的 `image_sha256` 全部一致，0 不符（`comparison/supplementary_checks.json` 第 f 项）。这些图片的 CLIP 特征是图片组预先计算的，这项检查把特征与共享原图对应了起来。逐行的 `text_input_sha256` 则由交接评估代码本身校验。
- **执行模式、确切命令、日志和新输出路径**：见 §3，日志在 `run_logs/`。
- **verify / audit / smoke / full 是否通过**：全部通过。

| 模式 | 结果 | 起止（PST） | 日志 | 新输出 |
|---|---|---|---|---|
| verify | `VERIFIED: 721 files; code revision 036e0ad…`，exit 0 | 16:08:46–16:08:52 | `run_logs/04_verify_log.txt` | — |
| audit | 三个审计 `"passed": true`，`AUDIT COMPLETE`，exit 0 | 16:14:48–16:15:21 | `run_logs/06_audit_log.txt` | `…\repro_20261105\outputs\audit_20261105` |
| smoke | `SMOKE COMPLETE`，exit 0（8 条，不作正式结果） | 16:15:40–16:16:50 | `run_logs/07_smoke_log.txt` | `…\repro_20261105\outputs\smoke_20261105` |
| full | 三个审计 `"passed": true`，结束时再次 `VERIFIED: 721 files`，`FULL COMPLETE`，exit 0 | 16:16:59–16:22:46 | `run_logs/08_full_log.txt` | `…\repro_20261105\outputs\full_20261105` |
| 14 项相关单元测试 | `Ran 14 tests … OK` | 16:25:04 | `run_logs/13_unit_tests_14_related_log.txt` | — |

`…` = `E:\Project\USC_master\Courses\cs566\big_proj\lastest`。完整逐样本输出约 39 MB，包含特征缓存和 114 组预测。
按交接约定，这部分不进 Git，只保存在本地和配套证据 ZIP 中，见 §11。

## 2. 环境与随机性

- **独立环境**：本机没有 `py` launcher，所以改用 uv 下载的 CPython 3.12.11 新建 venv，命令是 `uv venv --python 3.12.11 --seed …\repro_20261105\venv312`。
  - venv 放在交接目录之外，这样交接目录始终和 ZIP 逐字节一致。
  - 依赖安装命令与交接 README 完全相同：先装 CPU 版 torch/torchvision，再 `-r repo/requirements-robustness-reproduction.txt`。
- **与参考环境的差异**，详见 `environment/versions_vs_reference.csv`：
  - 17 个锁定包的版本与参考 **完全一致**。
  - 不同的只有：Python 3.12.11（参考 3.12.1）；torch/torchvision 用 `+cpu` 版（参考 `+cu128`，但参考同样用 CPU 推理）；以及若干没有锁定的间接依赖，如 networkx 3.7、python-dateutil 4.0.0、fonttools 4.68.0。
- **seed 与固定设置**（均由交接代码固定，我没有修改任何参数）：
  - 训练 seed：42、43、44，只加载已保存的 checkpoint，不训练。
  - 扰动 seed：2026。视觉 bundle 的协议指纹 `a94dc783…`，processor 指纹 `28509fc8…`；文本协议 `text_v1_proposed` 的指纹 `ff6e6900…`。
  - 配对 bootstrap：seed 20261104，4,000 次。
  - 推理：CPU float32，无 autocast。所有步骤都设置了 `OMP_NUM_THREADS=MKL_NUM_THREADS=4`（由 `reproduce_multimodal_handoff.py` 设置），图片 MLP 与文本评估器还另外调用了 `torch.set_num_threads(4)`。
  - batch size：分类头 256，DistilBERT 32；DistilBERT 运行时离线（`HF_HUB_OFFLINE=1`）。
  - 阈值固定 0.5；clean 与历史分数的容差为 0.01 Macro-F1。

## 3. 确切命令

下面按实际执行顺序给出 PowerShell 写法，方便组员照抄。
实际执行情况：`uv venv` 是在 PowerShell 中运行的，其余步骤是在 Git Bash 中用同样的参数运行的。
主要运行（日志 01、04、06、07、08、11、13、17）的日志里有逐字的 `### CMD:` 行；完整流程运行的子进程命令记录在 `RUN` 行中。其余检查的命令就是下面列出的这些，用法也写在各 `tools/` 脚本的 docstring 中。

```powershell
$W = 'E:\Project\USC_master\Courses\cs566\big_proj\lastest\repro_20261105'
$H = "$W\handoff\multimodal-robustness-handoff-20261104"
$data = 'E:\Project\USC_master\Courses\cs566\big_proj\data\MMSoc_Memotion_exported'
# 0) 解压：用 Python zipfile 把交接 ZIP 解压到全新目录 $W\handoff，先跑 zipfile.testzip()，CRC 全部通过
#    共享数据 MMSoc_Memotion_exported.zip 也用同样方式解压到 $data
#    （train 5,593 / validation 699 / test 700 张图 + 3 个 metadata.csv）
#    注意：Git Bash 自带的 unzip 6.00 会弄坏中文文件名，导致 verify 失败，见 §8-2
uv venv --python 3.12.11 --seed "$W\venv312"                                   # 日志 00
$python = "$W\venv312\Scripts\python.exe"
Set-Location $H
& $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu   # 日志 01
& $python -m pip install -r repo/requirements-robustness-reproduction.txt                                     # 日志 01
Get-FileHash -Algorithm SHA256 'E:\Project\USC_master\Courses\cs566\big_proj\lastest\multimodal-robustness-handoff-20261104.zip', "$data\validation\metadata.csv"   # 日志 02（实际用的是 Git Bash 的 sha256sum）
& $python -I -X utf8 "$W\tools\hash_tree.py" $data "$W\checks\dataset_tree_sha256_BEFORE.tsv"               # 日志 03，复现前
& $python repo/scripts/reproduce_multimodal_handoff.py --mode verify                                          # 日志 04
& $python repo/scripts/reproduce_multimodal_handoff.py --mode audit --data $data --out "$W\outputs\audit_20261105"   # 日志 06
& $python repo/scripts/reproduce_multimodal_handoff.py --mode smoke --data $data --out "$W\outputs\smoke_20261105"   # 日志 07
& $python repo/scripts/reproduce_multimodal_handoff.py --mode full  --data $data --out "$W\outputs\full_20261105"    # 日志 08
# 独立比对与检查：脚本在 $W\tools，与本目录 tools/ 相同；只读交接包、数据和新输出
Set-Location $W
& $python -I -X utf8 tools\compare_dirs.py --ref "$H\repo\outputs\multimodal_text\text_v1_20261104\analysis" --new "$W\outputs\audit_20261105\text\analysis" --report "$W\checks\audit_vs_reference\text_analysis.csv"   # 日志 09（共 8 组目录，见日志）
& $python -I -X utf8 tools\compare_visual_bundle_zip.py "..\images\multimodal-visual-handoff-20261103 3(1).zip" "$H\assets\image_visual_handoff"   # 日志 10
& $python -I -X utf8 tools\compare_with_reference.py --handoff $H --new "$W\outputs\full_20261105" --data $data --out "$W\checks\full_vs_reference"   # 日志 11
& $python -I -X utf8 tools\hash_tree.py $data "$W\checks\dataset_tree_sha256_AFTER.tsv"                      # 日志 12，另见 FINAL（日志 18）
& $python -I -X utf8 tools\check_inputs_ids_threshold.py --handoff $H --data $data --new-text-features "$W\outputs\full_20261105\text\validation\features" --out "$W\checks\inputs_ids_threshold_check.json"   # 日志 14
& $python -I -X utf8 tools\near_threshold_report.py $H "$W\outputs\full_20261105" "$W\checks\full_vs_reference\13_near_threshold_predictions.csv"   # 日志 15
& $python -I -X utf8 tools\supplementary_checks.py --handoff $H --new "$W\outputs\full_20261105" --data $data --checks "$W\checks" --out "$W\checks\supplementary_checks.json"   # 日志 17
# 14 项相关测试；-B 不写 .pyc，保持交接目录不变                                                              # 日志 13
Set-Location "$H\repo"
& $python -B -X utf8 -m unittest -v tests.test_handoff_entry tests.test_image_mlp_control tests.test_text_perturbations tests.test_visual_handoff_guards
```

日志 12 和日志 18 是运行后的完整性复查：重新核对 `SHA256SUMS`、清点文件和 `__pycache__`、再跑一次 verify、比较数据 tree，以及核对新输出与各自 manifest 中的 hash。
日志 16 是有意做的 Git Bash `unzip` 对照试验，见 §8-2。

流程上的几点说明：

- 两个 ZIP 的解压步骤没有单独写日志。事后核对确认：解压出的交接目录与 ZIP 的 723 个成员逐字节一致，数据目录与数据 ZIP 的 6,995 个成员一致。
- verify（16:08:46）运行时，第二步依赖安装（16:08:43–16:11:29）还没结束。verify 只用标准库，不受影响；audit/smoke/full 都在安装完成之后运行。
- `00_uv_venv` 日志没有记录退出码，但 venv 随后能正常使用。

另外还做了以下检查：

- 用 GNU `sha256sum -c` 独立核对 `SHA256SUMS.txt`，722/722 通过。
- 确认交接包内嵌的 `assets/image_visual_handoff/` 与图片组原始 ZIP `multimodal-visual-handoff-20261103 3(1).zip` 的 67 个文件内容完全一致（`run_logs/10_…`）。
- 复现后再次对交接目录做 verify 和文件清点（`run_logs/12_post_run_integrity_log.txt`）。在单元测试、ID/阈值检查和补充检查都完成之后，又做了一次最终复查（`run_logs/18_final_integrity_log.txt`）：722/722 一致，没有多余文件，verify 通过，数据 tree 不变。

## 4. 验证结果（本次 full；数字由 `tools/render_record_tables.py` 从比对 CSV 直接生成，没有手抄）

全部 114 组的逐 seed 表格（即模板里的 model/seed/condition/Macro-F1/Accuracy/F1_0/Recall_0/F1_1/与参考差值，另加 Precision_0 和混淆计数）
见 [per_seed_results_114.md](per_seed_results_114.md)，机器可读版见 `comparison/full_vs_reference/12_review_template_table_all_114.csv`。
所有 114 行的“与参考差值”都是 0。

表 A 中，视觉融合的“绝对差”是 2.7e-7–4.8e-7，原因是历史 `metrics_validation.json` 只保留了 6 位小数。这张表与参考 run 的同名 CSV 逐字节相同。
用 checkpoint 中保存的完整精度分数比较时，差都是 0：图片 MLP 与文本 MLP 的 6 个头如此，文本实验中同样这 3 个融合头也如此。
表 B 只给出 Macro-F1 和 F1_0 的样本 SD，其余列只列均值。全部指标的三 seed 样本 SD 见 `results/*/validation/aggregate.csv`，与参考的逐项对照见 `comparison/full_vs_reference/07_aggregate_mean_sd_comparison.csv`。

### A. clean 与历史分数（容差 0.01 Macro-F1）

| 实验 | 模型 | seed | 历史 clean Macro-F1 | 本次 clean Macro-F1 | 绝对差 | 状态 |
|---|---|---|---|---|---|---|
| 视觉 | 融合 MLP | 42 | 0.533637 | 0.533637 | 2.7e-07 | passed |
| 视觉 | 融合 MLP | 43 | 0.531473 | 0.531473 | 4.8e-07 | passed |
| 视觉 | 融合 MLP | 44 | 0.544058 | 0.544058 | 3.5e-07 | passed |
| 视觉 | 图片 MLP | 42 | 0.556835 | 0.556835 | 0 | passed |
| 视觉 | 图片 MLP | 43 | 0.535171 | 0.535171 | 0 | passed |
| 视觉 | 图片 MLP | 44 | 0.545703 | 0.545703 | 0 | passed |
| 文本 | 文本 MLP | 42 | 0.490285 | 0.490285 | 0 | passed |
| 文本 | 文本 MLP | 43 | 0.477149 | 0.477149 | 0 | passed |
| 文本 | 文本 MLP | 44 | 0.491201 | 0.491201 | 0 | passed |
| 文本 | 融合 MLP | 42 | 0.533637 | 0.533637 | 0 | passed |
| 文本 | 融合 MLP | 43 | 0.531473 | 0.531473 | 0 | passed |
| 文本 | 融合 MLP | 44 | 0.544058 | 0.544058 | 0 | passed |

### B. 各条件三 seed 均值 ± 样本 SD（ddof=1），本次 full 结果

“与参考最大差”取该行 8 个指标的均值和 SD 与参考 aggregate.csv 的最大绝对差。

| 模型 | 条件 | Macro-F1 | Accuracy | F1_0 | Recall_0 | Precision_0 | F1_1 | 预测翻转率 | 与参考最大差 |
|---|---|---|---|---|---|---|---|---|---|
| 融合 MLP（视觉扰动） | clean | 0.5364 ± 0.0067 | 0.6819 | 0.2772 ± 0.0260 | 0.2671 | 0.2932 | 0.7955 | — | 0 |
| 融合 MLP（视觉扰动） | blur_sigma1 | 0.5136 ± 0.0064 | 0.6714 | 0.2370 ± 0.0283 | 0.2236 | 0.2556 | 0.7902 | — | 0 |
| 融合 MLP（视觉扰动） | blur_sigma2 | 0.5185 ± 0.0064 | 0.6648 | 0.2536 ± 0.0204 | 0.2484 | 0.2611 | 0.7835 | — | 0 |
| 融合 MLP（视觉扰动） | blur_sigma4 | 0.4681 ± 0.0067 | 0.6953 | 0.1205 ± 0.0184 | 0.0911 | 0.1794 | 0.8157 | — | 0 |
| 融合 MLP（视觉扰动） | occlusion_10 | 0.5289 ± 0.0138 | 0.6681 | 0.2732 ± 0.0209 | 0.2712 | 0.2768 | 0.7847 | — | 0 |
| 融合 MLP（视觉扰动） | occlusion_25 | 0.5406 ± 0.0070 | 0.6686 | 0.2983 ± 0.0172 | 0.3064 | 0.2913 | 0.7829 | — | 0 |
| 融合 MLP（视觉扰动） | occlusion_40 | 0.5289 ± 0.0173 | 0.6543 | 0.2861 ± 0.0356 | 0.3023 | 0.2723 | 0.7718 | — | 0 |
| 融合 MLP（视觉扰动） | gray | 0.4348 ± 0.0019 | 0.7635 | 0.0039 ± 0.0068 | 0.0021 | 0.0333 | 0.8658 | — | 0 |
| 图片 MLP 对照 | clean | 0.5459 ± 0.0108 | 0.7144 | 0.2695 ± 0.0245 | 0.2298 | 0.3297 | 0.8223 | — | 0 |
| 图片 MLP 对照 | blur_sigma1 | 0.5118 ± 0.0116 | 0.7177 | 0.1950 ± 0.0376 | 0.1511 | 0.2879 | 0.8285 | — | 0 |
| 图片 MLP 对照 | blur_sigma2 | 0.5178 ± 0.0094 | 0.7253 | 0.2025 ± 0.0479 | 0.1573 | 0.3287 | 0.8330 | — | 0 |
| 图片 MLP 对照 | blur_sigma4 | 0.4479 ± 0.0067 | 0.7496 | 0.0398 ± 0.0156 | 0.0228 | 0.1775 | 0.8560 | — | 0 |
| 图片 MLP 对照 | occlusion_10 | 0.5123 ± 0.0149 | 0.6600 | 0.2445 ± 0.0422 | 0.2422 | 0.2502 | 0.7801 | — | 0 |
| 图片 MLP 对照 | occlusion_25 | 0.5224 ± 0.0114 | 0.6514 | 0.2754 ± 0.0486 | 0.2940 | 0.2647 | 0.7693 | — | 0 |
| 图片 MLP 对照 | occlusion_40 | 0.5303 ± 0.0098 | 0.6629 | 0.2830 ± 0.0539 | 0.2981 | 0.2808 | 0.7776 | — | 0 |
| 图片 MLP 对照 | gray | 0.4349 ± 0.0000 | 0.7697 | 0.0000 ± 0.0000 | 0.0000 | 0.0000 | 0.8698 | — | 0 |
| 文本 MLP（文本扰动） | clean | 0.4862 ± 0.0079 | 0.6052 | 0.2390 ± 0.0065 | 0.2692 | 0.2151 | 0.7334 | 0.0% | 0 |
| 文本 MLP（文本扰动） | char_delete_05 | 0.4806 ± 0.0092 | 0.5813 | 0.2521 ± 0.0104 | 0.3064 | 0.2144 | 0.7091 | 11.1% | 0 |
| 文本 MLP（文本扰动） | char_delete_10 | 0.4591 ± 0.0113 | 0.5289 | 0.2662 ± 0.0158 | 0.3727 | 0.2080 | 0.6519 | 22.5% | 0 |
| 文本 MLP（文本扰动） | char_delete_20 | 0.4126 ± 0.0355 | 0.4254 | 0.3392 ± 0.0184 | 0.6439 | 0.2312 | 0.4861 | 41.7% | 0 |
| 文本 MLP（文本扰动） | char_substitute_05 | 0.4763 ± 0.0149 | 0.5451 | 0.2871 ± 0.0032 | 0.3975 | 0.2250 | 0.6655 | 15.7% | 0 |
| 文本 MLP（文本扰动） | char_substitute_10 | 0.4302 ± 0.0122 | 0.4502 | 0.3251 ± 0.0089 | 0.5756 | 0.2267 | 0.5353 | 32.3% | 0 |
| 文本 MLP（文本扰动） | char_substitute_20 | 0.3062 ± 0.0233 | 0.3090 | 0.3464 ± 0.0046 | 0.7950 | 0.2215 | 0.2659 | 56.4% | 0 |
| 文本 MLP（文本扰动） | word_delete_10 | 0.4783 ± 0.0090 | 0.5923 | 0.2346 ± 0.0081 | 0.2712 | 0.2069 | 0.7221 | 3.5% | 0 |
| 文本 MLP（文本扰动） | word_delete_20 | 0.4754 ± 0.0046 | 0.5818 | 0.2393 ± 0.0025 | 0.2857 | 0.2061 | 0.7115 | 11.0% | 0 |
| 文本 MLP（文本扰动） | word_delete_30 | 0.4821 ± 0.0051 | 0.5885 | 0.2475 ± 0.0071 | 0.2940 | 0.2139 | 0.7167 | 14.8% | 0 |
| 文本 MLP（文本扰动） | no_text | 0.1872 ± 0.0000 | 0.2303 | 0.3744 ± 0.0000 | 1.0000 | 0.2303 | 0.0000 | 71.1% | 0 |
| 融合 MLP（文本扰动） | clean | 0.5364 ± 0.0067 | 0.6819 | 0.2772 ± 0.0260 | 0.2671 | 0.2932 | 0.7955 | 0.0% | 0 |
| 融合 MLP（文本扰动） | char_delete_05 | 0.5242 ± 0.0103 | 0.6695 | 0.2617 ± 0.0067 | 0.2547 | 0.2727 | 0.7867 | 5.8% | 0 |
| 融合 MLP（文本扰动） | char_delete_10 | 0.5333 ± 0.0091 | 0.6567 | 0.2944 ± 0.0179 | 0.3126 | 0.2823 | 0.7723 | 10.7% | 0 |
| 融合 MLP（文本扰动） | char_delete_20 | 0.5157 ± 0.0098 | 0.6080 | 0.3057 ± 0.0169 | 0.3768 | 0.2598 | 0.7257 | 18.3% | 0 |
| 融合 MLP（文本扰动） | char_substitute_05 | 0.5287 ± 0.0125 | 0.6600 | 0.2805 ± 0.0287 | 0.2899 | 0.2753 | 0.7768 | 7.8% | 0 |
| 融合 MLP（文本扰动） | char_substitute_10 | 0.5364 ± 0.0096 | 0.6395 | 0.3195 ± 0.0231 | 0.3706 | 0.2856 | 0.7534 | 15.1% | 0 |
| 融合 MLP（文本扰动） | char_substitute_20 | 0.5268 ± 0.0077 | 0.6032 | 0.3388 ± 0.0242 | 0.4451 | 0.2763 | 0.7148 | 21.1% | 0 |
| 融合 MLP（文本扰动） | word_delete_10 | 0.5314 ± 0.0109 | 0.6781 | 0.2698 ± 0.0077 | 0.2588 | 0.2870 | 0.7930 | 3.0% | 0 |
| 融合 MLP（文本扰动） | word_delete_20 | 0.5332 ± 0.0100 | 0.6776 | 0.2740 ± 0.0173 | 0.2650 | 0.2872 | 0.7924 | 6.4% | 0 |
| 融合 MLP（文本扰动） | word_delete_30 | 0.5270 ± 0.0073 | 0.6686 | 0.2687 ± 0.0079 | 0.2650 | 0.2756 | 0.7853 | 7.7% | 0 |
| 融合 MLP（文本扰动） | no_text | 0.5156 ± 0.0190 | 0.5856 | 0.3348 ± 0.0301 | 0.4576 | 0.2675 | 0.6963 | 24.1% | 0 |

### C. 逐样本预测与参考的一致性

| 实验 | 预测组 | 行数 | 文件逐字节一致 | 预测标签不一致 | 概率完全相等的行 | 最大 \|Δp\| | ID/顺序 | 标签 | p≥0.5 规则 |
|---|---|---|---|---|---|---|---|---|---|
| 融合 MLP × 8 视觉条件 | 24 | 16776 | 0/24 | 0 | 13316/16776 | 1.8e-07 | 一致 | 一致 | 全部满足 |
| （融合扩展列文件） | 24 | 16776 | 0/24 | 0 | 13316/16776 | 1.8e-07 | 一致 | 一致 | 全部满足 |
| 图片 MLP × 8 视觉条件 | 24 | 16776 | 3/24 | 0 | 13870/16776 | 2.4e-07 | 一致 | 一致 | 全部满足 |
| 文本 MLP + 融合 × 11 文本条件 | 66 | 46134 | 0/66 | 0 | 20023/46134 | 1.2e-06 | 一致 | 一致 | 全部满足 |

### D. 文本扰动：派生字符串与新提取的 DistilBERT 特征

| 条件 | 派生文本与参考逐字节一致 | 实际改变文本数 | token 输入改变数 | 实际加权比例 | 特征张量完全相等 | 特征最大 \|Δ\| |
|---|---|---|---|---|---|---|
| clean | 是 | 0/699 | 0/699 | 0.0000 | 否 | 4.3e-06 |
| char_delete_05 | 是 | 667/699 | 667/699 | 0.0430 | 否 | 3.8e-06 |
| char_delete_10 | 是 | 693/699 | 693/699 | 0.0933 | 否 | 5.2e-06 |
| char_delete_20 | 是 | 698/699 | 698/699 | 0.1939 | 否 | 4.3e-06 |
| char_substitute_05 | 是 | 667/699 | 667/699 | 0.0430 | 否 | 3.3e-06 |
| char_substitute_10 | 是 | 693/699 | 693/699 | 0.0933 | 否 | 4.3e-06 |
| char_substitute_20 | 是 | 698/699 | 698/699 | 0.1939 | 否 | 5.0e-06 |
| word_delete_10 | 是 | 489/699 | 489/699 | 0.0686 | 否 | 4.8e-06 |
| word_delete_20 | 是 | 669/699 | 669/699 | 0.1731 | 否 | 4.3e-06 |
| word_delete_30 | 是 | 680/699 | 680/699 | 0.2700 | 否 | 3.8e-06 |
| no_text | 是 | 699/699 | 699/699 | 0.0000 | 否 | 9.5e-07 |

### E. 随机图片替换（融合，无标签诊断）

做法是保留原文本，把图片换成固定置换中其他样本的 clean 图像特征（`donor_map`），然后看预测变化。

- **本次结果**：
  - 融合预测翻转率 **0.3267 ± 0.0490**，seed 42/43/44 分别为 0.3720/0.2747/0.3333。
  - 平均概率绝对变化 **0.2945 ± 0.0250**，各 seed 分别为 0.3228/0.2757/0.2850。
- **与参考对比**：
  - 3 个 seed 的翻转标记都是 0 处分歧，替换后的预测标签也是 0 处分歧。
  - 概率最大差 1.5e-7；汇总值的最大差 1.6e-9。
  - 与 `docs/multimodal_visual_validation.md:97-98` 中的 0.3267、0.0490、0.2945 一致。
- 数据来源：`results/visual/validation/replacement_*`、`comparison/full_vs_reference/04_replacement_diagnostic_comparison.csv`、`comparison/supplementary_checks.json` 第 a 项。

## 5. 699 条 ID/顺序/标签、0.5 阈值、三 seed 均值/样本 SD 是否一致

- **ID/顺序/标签：一致。** 检查结果见 `comparison/inputs_ids_threshold_check.json`，以及 `02_prediction_groups_comparison.csv` 中的 ID 与标签列。
  - validation 正好 699 行，ID 依次为 `validation_000000`…`validation_000698`，没有重复，与 train/test 的 ID 无交集。
  - `sarcasm_binary` 与 `sarcasm` 文本列一致。
  - 类别分布：class 0（非讽刺）161 条，class 1（讽刺）538 条。
  - 与数据集逐条一致的对象：`sample_manifest.csv`（ID 与标签）；`donor_map.csv`（是一个无自身替换的置换）；原文本缓存 `validation.pt`；8 个图像特征缓存；11 个新文本特征缓存和 11 个派生文本 jsonl；新旧两边 114 + 24 组预测文件，以及 3 个 replacement 文件。
- **固定阈值 0.5：一致。** 新旧两边的全部预测文件都满足 `predicted_label == int(probability_1 >= 0.5)`，没有违反。9 个 checkpoint 配置的 `threshold` 都是 0.5，各 manifest 与文本协议也写明 0.5。
  - 离阈值最近的预测：在 |p−0.5| < 1e-4 范围内共有 32 个预测（任一侧满足即计入），其中 < 1e-5 的有 2 个。
  - 最近的一个是 `validation_000365`，文本 MLP、char_delete_10、seed 44：新 p = 0.50000286，参考 p = 0.50000292，两边都判为 1。
  - 这 32 个预测新旧两边的标签都相同，见 `13_near_threshold_predictions.csv`。
- **三 seed 均值 / 样本 SD（ddof=1）：一致。** 我自己按混淆计数重算后，38 组 × 8 个指标的均值和 SD 都与新 `aggregate.csv` 一致（差 < 1e-12），与参考 `aggregate.csv` 的差为 0，见 `07_aggregate_mean_sd_comparison.csv`。

## 6. class 0（非讽刺类）重点

- 114 组的 TN、FP、precision_0、recall_0、F1_0 与参考的差全部为 0。
- 我用自己的混淆计数公式（不用 sklearn）重算了一遍，与新 `metrics.csv` 一致，见 `06_metric_integrity_issues.csv`：0 条问题。
- 各条件的 class-0 均值见 §4 表 B。下面几项与交接里的解读直接相关：
  - **clean**：融合 F1_0 = 0.2772 ± 0.0260，Recall_0 = 0.2671；图片 MLP F1_0 = 0.2695 ± 0.0245，Recall_0 = 0.2298。
  - **灰图 gray**：
    - 融合 F1_0 = 0.0039 ± 0.0068。三个 seed 的 TN 分别是 0/0/1，预测为 0 的条数分别是 3/2/10。
    - 图片 MLP 三个 seed 的 F1_0 都是 0，也就是全部预测为讽刺。
    - “全部预测为 1”的多数类基线 Macro-F1 = 0.4349。图片 MLP 正好等于这个值，融合为 0.4348。**“灰图下非讽刺类识别接近失效”成立。**
  - **强模糊 blur_sigma4**：融合 F1_0 = 0.1205，图片 MLP 只有 0.0398，class 0 也明显崩塌。
  - **文本扰动**：char_substitute_20 下，融合 Recall_0 从 0.2671 升到 0.4451，Accuracy 从 0.6819 降到 0.6032。no_text 下文本 MLP 全部预测为 0（Recall_0 = 1，F1_1 = 0）。
  - 这与交接里“总 Macro-F1 看似稳定，实为两类错误相互抵消”的说法一致。

## 7. 数值差异与排查

1. **现象**：114 组预测 CSV 中，只有 3 组与参考逐字节相同，即图片 MLP 在 gray 条件下的 3 个 seed（输入完全相同，输出也恰好逐位相同）。其余文件的差异都在 `probability_1` 的 float32 末位：
   - 融合（视觉扰动）：最大 |Δp| 1.8e-7。
   - 图片 MLP：最大 |Δp| 2.4e-7。
   - 文本实验：最大 |Δp| 1.2e-6。
   - 文本实验的 11 个新特征缓存都与参考不完全相等：最大 |Δ| 5.25e-6，平均约 8e-8；参考 run 自己相对原缓存也有 8.1e-6 的误差。
2. **影响**：
   - 预测标签 0 处分歧，所有标签级指标、区间和案例选择都与参考完全一致。
   - 受影响的只有概率派生的诊断量，具体如下，详见 `09_table_cell_differences.csv`：
     - 文本 `mean_abs/signed_probability_change`（≤ 9.7e-8）
     - visual replacement 的 `mean_signed_probability_change`（≤ 3.7e-9）
     - 历史 clean 概率漂移（≤ 7.5e-9）
     - 文本 clean 漂移 `max_abs_probability_difference`，各 seed 从参考的 2.12e-6/2.92e-6/1.73e-6 变为 2.50e-6/2.47e-6/1.79e-6，单项变化 ≤ 4.5e-7
     - 图片 MLP 案例表 `review_cases.csv` 中的 `*_mean_p1`（≤ 6.0e-8）；visual `replacement_summary.json`（≤ 1.6e-9）
   - 文本 clean 特征与原缓存的 parity 是 max 7.63e-6、mean 2.13e-7，参考为 8.11e-6、2.13e-7，都远低于 1e-4 的限制。
3. **排查与判断**：
   - 视觉部分的输入（图像特征缓存 + 原文本缓存）与参考逐字节相同，但输出仍有几个 float32 ulp 的差异（≤ 2.4e-7）。这说明差异来自 CPU 上 float32 矩阵运算的实现，例如 BLAS/oneDNN 内核选择、累加顺序。
   - 本机是 AMD + AVX2，参考机的 CPU 型号没有记录（见 §8-6）。
   - 派生文本与参考逐字节相同，所以文本实验的差异来自 DistilBERT 在 CPU 上的数值，而不是扰动规则本身。
   - 按交接 README 的要求，我保留了这些差值，**没有为了“一致”去改 seed、阈值或数据**。
   - 补充：smoke（8 条）与参考 smoke 的情况相同，概率差 ≤ 8.9e-7，标签和指标都一致（`comparison/smoke_vs_reference/`）。
   - 补充：audit 用参考输出在新环境里重做审计，重生成的分析表、`audit.json` 和全部图都与参考 **逐字节相同**。唯一的差别是 `review_cases.csv` 里的 `image_abspath`，即本机数据集的绝对路径（`comparison/audit_vs_reference/`）。

## 8. 发现的问题与建议（都不影响本次复现结论）

1. **ZIP 外部校验值：已核对一致**。
   - 交接 README 要求“先检查外部 ZIP SHA256 再解压”，但我收到的 ZIP 旁边没有 `.sha256` 文件。
   - 后来在 GitHub `multimodal_yi` 分支找到了作者的记录：commit `dc06cd0`（“Record handoff checksum and fresh-directory reproduction”）新增的 `Team_Review/multimodal/robustness_20261104/handoff_release.json`，其中记录 `archive_sha256 = 7e64decf…e1456`、`archive_bytes = 320901184`。
   - 这与本次计算的值完全一致（`run_logs/18_…` 第 5 项）。
   - 建议之后把 `.sha256` 文件与 ZIP 放在一起分享，或在 README 中直接写出 hash，方便组员解压前就能核对。
2. **Git Bash 的 `unzip` 会弄坏中文文件名，导致 verify 失败（已实测）**：
   - ZIP 已设置 UTF-8 文件名标志，但 Git for Windows 自带的 Info-ZIP UnZip 6.00 仍按旧编码写出文件名，6 个中文名文件的名字变成乱码。日志里只显示 5 个不同的乱码名，因为 `SUMMARY_中文.md` 有两份。
   - 随后 verify 报错 `ValueError: Unsafe/missing handoff member: assets/image_visual_handoff/README_运行说明.txt`，见 `run_logs/16_infozip_unzip_then_verify_test_log.txt`。
   - 用 Python `zipfile` 解压没有这个问题，这是我实际使用的方式。建议在交接 README 里注明解压方式。
   - 另外，图片组原始 ZIP 本身没有设置 UTF-8 标志：用 Python 解压时中文名需要按 cp437 → UTF-8 还原。内容核对一致。
3. **`SHA256SUMS.txt` 是 CRLF 换行**：直接 `sha256sum -c SHA256SUMS.txt` 会让 722 行全部报 `FAILED open or read`（`run_logs/05a_…`）。Linux/macOS 组员需要先去掉 `\r`：`tr -d '\r' < SHA256SUMS.txt | sha256sum -c -`。Python 的 verify 不受影响。
   - 附：三个数字的关系。verify 报的 721 是 `MANIFEST.json` 中 `files_sha256` 的条数，不含它自己；`SHA256SUMS.txt` 有 722 行，即 721 加上 `MANIFEST.json`；ZIP 有 723 个文件成员，即 722 加上 `SHA256SUMS.txt`。
   - `SHA256SUMS.txt` 本身不受包内任何校验保护。
4. **Linux/macOS 上 audit/smoke 可能失败**（按代码推断，未在 Linux/macOS 实机运行）：
   - 图片组适配器 `assets/image_visual_handoff/evaluate_multimodal_visual.py:424` 用 `str(p.relative_to(out))` 写 `output_sha256`。在 Windows 上，参考 visual manifest 的 74 个键中有 67 个是反斜杠路径，例如 `predictions\clean\seed42.csv`。
   - 读取这些键的代码有三处：`summarize_visual_validation.py`（`run/relative`）、`evaluate_image_mlp_control.check_fusion_run`、`analyze_image_mlp_control.audit`。
   - 在 POSIX 上，这样的键会被当成一个带反斜杠的单一文件名，所以 audit 和 smoke 校验参考 visual 输出时会找不到文件。smoke 会受影响，是因为它用参考 visual 输出作为 `--fusion-run`。
   - full 在 Mac/Linux 上自己生成 manifest，应该不受影响。
   - 建议读取时统一做 `relative.replace('\\', '/')`。适配器属于 bundle，有 hash 固定，不宜直接改。另外两个 run 用的是 `as_posix()`，没有这个问题。这一条交给代码审核的组员确认。
5. **`repository_commit` 记录为 `null`**：交接 ZIP 里的 `repo/` 不含 `.git`，所以新 visual manifest 记的是 null；参考 run 是在 git checkout 中执行的，记的是 `1211a63…`。本次实际运行的源码 hash 与参考逐项相同（`repository_source_sha256`、`runner_sha256`、`script_sha256` 一致，见 `11_manifest_field_comparison.csv`），commit 以 `MANIFEST.json` 中的 `036e0ad…` 为准。
6. **建议在环境记录中加入 CPU 型号与 BLAS 信息**：例如 `platform.processor()`、`torch.backends.cpu.get_cpu_capability()`、`torch.__config__.show()`。跨机的 1e-7 级概率差异目前无法归因到具体硬件。
7. **离阈值很近的样本**：有 32 个预测离 0.5 不到 1e-4，最近的只差 2.9e-6。本次跨机的最大概率差是 1.2e-6，没有造成翻转。换到别的硬件（如 Apple Silicon 或 GPU）时，少数样本有可能翻转。对这 32 个预测逐一模拟翻转：该组 F1_0 变化 0.0005–0.0048，Macro-F1 变化 0.0008–0.0027（`supplementary_checks.json` 第 e 项），三 seed 均值的变化只有这个的约 1/3，仍在 0.01 容差以内。如果出现，应按 README 记录逐样本分歧，不要强行对齐。
8. **DistilBERT 加载报告中的 `UNEXPECTED` 键**（`vocab_transform`、`vocab_layer_norm`、`vocab_projector`）是预训练 MLM 输出头，`DistilBertModel` 不使用这些权重。clean 特征 parity 检查也通过了，是无害的提示。
9. **文档笔误**：`repo/docs/multimodal_visual_mlp_control.md:55` 写“强模糊时……图片 linear 仍为 0.2215”。
   - 图片组参考数据 `assets/image_visual_handoff/image_reference/aggregate.csv` 中，blur_sigma4 的 `f1_0_mean` 实际是 **0.2202**（0.22019936）。
   - 这个值是输入参考，不在本次重跑的 114 组之内，结论（linear 0.220 > 融合 0.121 > 图片 MLP 0.040）不变。
   - 这是交叉核验 agent 发现的，我已用原始文件复核（`supplementary_checks.json` 第 b 项）。
10. **数据集属性，已记录、未修改**：
    - train/validation/test 的 ID 互不重叠，但 validation 与 train 之间有内容重复。
    - `validation_000392`（标签 0）与 `train_000241`（标签 **1**）的图片逐字节相同，`text_input` 也完全相同，是一对 **标签相互矛盾** 的跨划分重复。
    - `validation_000467` 与 `train_003688` 同样是图片和文本都相同（两者标签都是 1）。
    - 另有 8 条 validation 的非空 `text_input` 能在 train 中找到完全相同的文本：`validation_000191`、`000392`、`000466`、`000467`、`000550`、`000565`、`000640`、`000682`。
    - 影响很小（2/699 是完全重复），新旧两边受影响完全相同。但如果报告声称“划分在内容上不重叠”，需要注明这一点。按要求我 **没有修改任何标签或划分**。
    - 我已用原始文件复核（`supplementary_checks.json` 第 c 项）。只对 train/validation 做了 hash 和文本比较，没有读取 Test 内容。
11. **统计解释提示**（属于另一位组员的审核范围，这里只做记录）：
    - 9 个 checkpoint 的 best epoch，是在同一份 699 条 validation 上按 Macro-F1（阈值 0.5）选出的。这是有记录的既有设计，见 `repo/README.md` 目标部分“按 Validation Macro-F1 选 epoch”以及 `repo/docs/decisions.md` 的 D10。
    - 因此 clean 验证分数带有一定的模型选择乐观偏差，扰动下降是同一 seed 内的配对比较。这与阈值无关，阈值从未调过。
12. **visual 的 `manifest.json` 没有顶层 `threshold` 字段**：0.5 只出现在 `checkpoints.*.config.threshold` 中，实际的判定规则是代码里的字面量（`evaluate_multimodal_visual.py:351`，`prob >= 0.5`）。image_mlp 与 text 的 manifest 都有顶层 `threshold: 0.5`。这只是记录完整性的小问题。
13. **文档中的另外两处数字问题**（交叉核验发现，我已复核；新旧两边的 CSV 一致，所以是文档问题，不是复现问题）：
    - `repo/docs/multimodal_text_robustness.md:80`，“融合，单词删除 30%”的区间下界写成 −0.0097。CSV 中的精确值是 −0.009649853，保留 4 位小数应为 **−0.0096**。
    - 同一文档写“最大特征误差 8.11e-6”和“clean 概率最大差约 2.12e-6、2.92e-6、1.73e-6”。这些依赖具体机器的数值，本次分别是 7.63e-6，以及 2.50e-6、2.47e-6、1.79e-6。建议在文档中注明“参考机器上的数值”。
    - `SUMMARY_中文.md` 中“强模糊、部分遮挡下融合有较高均值”：occlusion_10 和 occlusion_25 确实如此，但 occlusion_40 下融合反而比图片 MLP 低 0.0014（区间跨 0）。这里的“部分”宜理解为“部分档位”。
14. **bootstrap 区间对随机种子的敏感性**（统计解释，供审核组员参考）：
    - `docs/multimodal_visual_mlp_control.md:43` 中，遮挡 10% 的“图片 drop − 融合 drop”区间 [+0.0008, +0.0518] 在 seed 20261104 下能精确复现，我自己重新实现的 bootstrap 也得到同样结果：[+0.000761, +0.051758]。脚本是 `tools/supplementary_checks.py` 第 d 项，日志见 `run_logs/17_…`。
    - 换用 seed 0–19（同样 4,000 次）时，下界在 −0.0011 到 +0.0011 之间，只有 15/20 排除 0；occlusion_25 只有 2/20 排除 0。
    - 交叉核验 agent 用另一组 seed（1–20）独立得到了同样的 15/20 和 2/20。
    - 因此“唯一排除 0 的区间”对 Monte Carlo 噪声敏感，再加上未做多重比较校正，不宜作为确定结论。文档里已经说明未校正。

## 9. 本记录没有覆盖的内容

- **语义审核不在本记录里**，已另行完成，见同级目录 [`../semantic_review_20261105/`](../semantic_review_20261105/README.md)。那份记录覆盖实际审核的样本 ID、OCR/附文、讽刺与幽默的边界、噪声是否改变含义；它由 AI 辅助完成，13 个核心案例待组员人工确认。
  - 本复现记录 **没有** 把任何自动案例标为“组员已人工确认”。新 run 自动选出的案例 ID 与参考完全相同：图片 MLP 对照 8 个，文本 6 个。
  - **没有修改任何标签。**
- **是否同意原报告的解释**：本记录只在数值层面表态，语义层面的意见见语义复核记录。数值层面我同意：
  - clean 下融合（0.5364）没有超过图片 MLP（0.5459），配对区间跨 0，不能声称融合提升。
  - 灰图下 class 0 接近失效。
  - 文本噪声下融合的 Macro-F1 看起来稳定，是两类错误相互抵消的结果，见 §6。
  - 文档中的数字问题见 §8-9 和 §8-13。
- **`visual_v1_proposed` / `text_v1_proposed` 的参数意见**：
  - 从复现角度确认：两个协议在新环境中都是确定性的。文本派生字符串逐字节相同，位置、计数等字段逐项相同；用三种方式独立重新生成，结果也相同。
  - 复现中看到的协议限制，供协议审核参考：
    - 由于“向下取整、不强制改变短文本”，实际生效比例低于名义值：字符删除和替换的 5%/10%/20% 实际为 4.30%/9.33%/19.39%；单词删除 10% 只改变了 489/699 条文本，加权比例 6.86%（表 D）。
    - 字符替换 20% 会让 2 条文本超过 128 token 而被截断（validation_000422、validation_000645）。
    - 另见 §8-7（离阈值很近的样本）、§8-11（模型选择偏差）、§8-14（bootstrap 种子敏感性）。
  - 协议本身是否合理（位置抽样/取整规则、分词与截断的影响、图内文字仍然存在等）留给协议审核和小组确认。

## 10. 是否可以继续下一项预先固定的训练对照

- **从复现角度看：可以。** 在独立的 Python 3.12 环境里，全部验证结果与参考在标签级完全一致，复现本身不构成阻碍。
- **按交接计划，仍需先完成以下两件事，再固定训练期模态 dropout 对照**：
  - 代码与扰动协议审核，包括 §8-4 的跨平台路径问题。案例的语义复核已由 AI 辅助完成（`../semantic_review_20261105/`），仍待组员人工确认。
  - 小组对两侧 `proposed_unconfirmed` 协议的确认。

## 11. 本目录文件

| 路径 | 内容 |
|---|---|
| `README.md` | 本记录 |
| `per_seed_results_114.md` | 114 组逐 seed 结果（模板表格） |
| `results/` | 本次 full 的精简结果：`aggregate.csv`、`metrics.csv`、clean 对照、`effective_text_changes`、`manifest.json`、`analysis/audit.json`、对照与区间表。与本地输出逐字节相同，hash 见 `results_manifest.json`。图与参考逐字节相同，所以不重复提交。 |
| `comparison/full_vs_reference/` | 与参考的逐项比对：文件 hash、114 组逐样本一致性、逐 seed 指标、三 seed 均值/SD、表格单元差、文本派生串与特征、manifest 字段、离阈值最近的预测。`comparison_summary.json` 是汇总。 |
| `comparison/inputs_ids_threshold_check.json` | 输入侧的 699 ID/顺序/标签、donor map、缓存，以及 9 个 checkpoint 的阈值 |
| `comparison/audit_vs_reference/`、`comparison/smoke_vs_reference/` | audit 重新审计输出、smoke 输出与参考的逐文件比对 |
| `comparison/dataset_unchanged_before_after.json` | 共享数据复现前后的 tree digest |
| `comparison/supplementary_checks.json` | 补充检查（日志 17）：随机替换诊断、两处文档数字、validation/train 重复样本、bootstrap 种子敏感性、单样本翻转影响、699 张图片的 hash 钉 |
| `comparison/independent_crosscheck.md` | AI 辅助的多角度独立交叉核验汇总（见 §12） |
| `environment/` | 机器信息、`pip freeze`、`pip check`、torch 构建信息，以及与参考环境的版本对照 |
| `run_logs/` | 全部原始日志。因为仓库 `.gitignore` 忽略 `*.log` 和 `logs/`，所以改名为 `*_log.txt`，内容未改动，来源见 `results_manifest.json`。 |
| `tools/` | 我写的只读比对/检查脚本，可用 `python -I -X utf8` 重跑 |
| `results_manifest.json` | 本目录每个文件的 SHA256，以及精简副本的来源路径与来源 hash。人工填写的 `README.md` 不纳入，其余文件可用 `python tools/verify_results_manifest.py` 校验（只用标准库，需要 Python ≥ 3.11）。 |
| `.gitattributes` | `* -text`：防止 Git 换行转换改变文件字节，避免 manifest 中的 hash 失效 |

**本地另存、不进 Git 的内容**，按交接约定保存在：

- `E:\Project\USC_master\Courses\cs566\big_proj\lastest\repro_20261105\`：`outputs/` 下的完整逐样本输出，`checks/` 下的完整数据 tree 清单，`venv312/`，以及原样解压的 `handoff/`。
- 证据 ZIP `independent_reproduction_evidence_20261105.zip`（26,872,099 bytes，SHA256 `12398ba6c8aba6375b74c682f5bed52b8faf53d341cee37d5693ed7e5377f981`）及同名 `.sha256`，在 `E:\Project\USC_master\Courses\cs566\big_proj\lastest\` 下，可以放到团队云盘。ZIP 里包含：完整的 full/smoke 输出、audit 重新生成的分析、全部日志、检查表（含数据 tree 清单）、环境记录、`tools/`，以及 7 个交叉核验子代理的脚本与输出。

## 12. 关于工具辅助

- 本次复现的命令执行、比对脚本编写和记录整理，是在 AI 编码助手（Claude Code）协助下完成的。
- 另外安排了 7 个相互独立的 AI 子代理，从原始文件分别重新核验以下 7 个方面，结果汇总在 `comparison/independent_crosscheck.md`：ID/顺序、阈值、class 0、指标与主要数字、概率/文本、完整性/日志、新鲜度/独立性。
  - 子代理不能读取我的比对结果。
  - 结论：**没有 blocking 问题**。它们新发现的文档笔误、数据集重复样本和 bootstrap 敏感性，我都用原始文件复核后写进了 §8。
- 这些都是机器核验，**不代替**人工审核。语义复核见同级目录 `../semantic_review_20261105/`，同样由 AI 辅助完成，待组员人工确认。
