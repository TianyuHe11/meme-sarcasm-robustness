# 多模态本周交付 / Matched multimodal validation — 2026-11-25

本周完成统一文字扰动评估、配对统计、逐例检查和 poster 材料。**模型未重新训练，clean 分数未改变。**
所有实验均为同一批 699 条 validation（0 类 161、1 类 538），Test 未评分，原始数据和标签未修改。

## 先看结论

| 三个训练 seed 的平均 Macro-F1 | Clean | 20% 删字符 | 20% 替换字符 | 20% 删词 |
|---|---:|---:|---:|---:|
| Fusion MLP | 0.536389 | 0.538161 | 0.513506 | 0.531064 |
| Text MLP control | 0.486212 | 0.404264 | 0.324614 | 0.474193 |

Clean image MLP = **0.545903 ± 0.010833**；fusion = **0.536389 ± 0.006729**；text MLP = **0.486212 ± 0.007862**。
± 为三个训练 seed 的样本 SD，不是置信区间。

- Clean fusion − text MLP = **+0.050178**, paired 95% CI **[0.009032, 0.092255]**。
- Clean fusion − image MLP = **−0.009514**, CI **[−0.036680, 0.017309]**：没有明确的图像对照增益。
- Blur σ=1/2/4 下 fusion − clean text MLP 分别为 **+0.027397 / +0.032325 / −0.018112**，
  CI 分别 **[−0.012017, 0.068150] / [−0.010164, 0.073578] / [−0.058192, 0.020381]**，全部包含 0。
  与文字组 frozen-linear 三 seed 对照比较，三档区间同样包含 0。不能写“模糊下显著优于文字”。
- 同一批 20% 替换字符下，fusion 比 text MLP 高 **0.188892**，CI **[0.149905, 0.226660]**。
  这是当前验证集、固定检查点和该次扰动下的条件性结果，不是最终 Test 或通用鲁棒性结论。
- Fusion 在该条件下 F1 只下降 0.022883，但平均 **22.6514%** 的标签翻转，平均概率变化 **0.188901**。
  图片保持不变，因此模型的输出确实对文字变化敏感；不能用相对稳定的总体 F1 推断它“完全忽略文字”。
  也不能据此证明它学会了图文语义互补或更好的校准。
- 文字组 frozen-linear 和 fine-tuned 模型不是同一个基线：前者在字符噪声下明显下降，后者并不普遍崩溃。
  正式文字噪声只有 seed 42，图中清楚标注；CSV 中另有 fusion seed 42 对照，不能冒充三 seed 比较。

## 本周新增内容

1. 从文字组 commit `3a49aa86b21df06dbfb69a9418806a55d242e044` 固定 6,291 条文本，直接使用保存的字符串。
   三类操作 × 5/10/20%，噪声 seed 2026。未重新生成另一套“同名”噪声。
2. 六个原有头（fusion/text MLP × seed 42/43/44）完成 clean + 9 条件，共 **60 组、41,940 条新预测**。
   Clean 六组标签均与旧记录一致；概率最大差约 2.93e-6，重新提取文字特征最大差约 8.11e-6。
3. 加入图片组及历史 image-MLP、文字组保存的预测，共审计 **130 组、90,870 条预测**，
   独立重算 sklearn 指标，完成 62 项配对比较。历史结果的复用不等于重新训练或重新提取图片特征。
4. 逐条输出包含 model/split/seed/condition/perturbation/severity/rate/perturbation_seed、
   协议及检查点 SHA256、输入文本 SHA256，避免依赖文件名猜测条件。
5. 5/10/20% 删词分别 **256/53/9** 条未变化；5% 替换字符有 8 条原文不变、10 条分词输入不变。
   10/20% 替换字符分别有 1/2 条超过 128 token。详见 `evidence/effective_text_changes.csv`。
6. 四张结果图和一张结构图（PNG + SVG）；六个按固定规则选择的案例，原图逐张 AI 辅助核对，人工确认留空。

## 如何复现

在仓库根目录运行。推荐 Python 3.12；本机为 3.12.1。下面的 `python` 必须指向你的项目环境。
所有命令要求新输出目录，避免覆盖已有结果。

### A. 只重算表格与图：Git 内容就足够

无需数据集、检查点、torch、网络或 GPU。

```powershell
python -m pip install -r multimodal_week/requirements-analysis.txt
python -m unittest multimodal_week.test_integrity -v
python -m multimodal_week.analyze --run Team_Review/multimodal/matched_text_20261125/evidence --out outputs/matched_text_reanalysis
python -m multimodal_week.figures --analysis outputs/matched_text_reanalysis --run Team_Review/multimodal/matched_text_20261125/evidence --out outputs/matched_text_figures
```

`results/metrics.csv`、`aggregate.csv`、`paired_comparisons.csv` 的数值应一致（浮点比较建议绝对误差 ≤1e-12）。
本机两次运行及 main 工作树已验证三张 CSV 逐字节一致；跨操作系统可能有换行符差异，应解析 CSV 比较。
`audit.json` 中的输入哈希检查必须通过；重新生成的输出哈希可能因换行符不同而变化。

### B. 完整重新推理：额外需要本地资产

- 共享的、未修改的 `MMSoc_Memotion_exported` 数据集。
- **2026-11-04 多模态交接包**解压后的顶层，内含 `repo/` 和 `assets/`。
  原 ZIP：`multimodal-robustness-handoff-20261104.zip`，320901184 字节；
  SHA256 `7e64decf4e2e5f0f130f0ae44f51808e8f6e15032385afc5760a24e15e6e1456`。
  已有成员可复用原包；还没有的成员从仓库负责人取得。本文不假设不存在的公开下载链接。
  `asset_contract.json` 列出每项必须匹配的相对路径及 SHA256。
- 离线 DistilBERT revision `1c4513b2eedbda136f57676a34eea67aba266e5c` 随交接包提供。
  严格加载原始 768-D first-token 特征、128 token、L2-normalized heads；不替换编码器。

```powershell
python -m pip install -r multimodal_week/requirements-inference.txt
$env:MEMOTION_DATA_DIR = 'D:\MemeProject\data\MMSoc_Memotion_exported'
$assetRoot = 'D:\Meme_Project\Handoffs\multimodal-robustness-handoff-20261104'
python -m multimodal_week.evaluate --handoff $assetRoot --data $env:MEMOTION_DATA_DIR --out outputs/matched_text_smoke --smoke
python -m multimodal_week.evaluate --handoff $assetRoot --data $env:MEMOTION_DATA_DIR --out outputs/matched_text_full
python -m multimodal_week.analyze --run outputs/matched_text_full --out outputs/matched_text_full_analysis
python -m multimodal_week.cases --run outputs/matched_text_full --data $env:MEMOTION_DATA_DIR --handoff $assetRoot --out outputs/matched_text_cases
```

本机已有环境可直接复用；不用复制 `.venv`。运行固定 CPU float32、4 threads、batch32。
torch 本机 wheel 为 2.11.0+cu128，但该评估不用 CUDA；环境详见 `evidence/manifest.json`。
新环境的 CPU wheel 允许使用，但必须通过 clean parity gate，不能跳过检查硬算结果。
encoder 的 MLM-head 权重被忽略是加载基础 DistilBERT 时的预期行为，基础编码器完整加载。

### C. 给第二位成员的最小复查

先执行 A 并确认三张结果 CSV 一致；再用 B 至少跑 smoke，有条件时完整运行。
记录系统、Python/包版本、命令、退出码、clean 特征误差、60 组预测的 label differences/max probability difference。
本机重复验证不是另一位成员的独立复现；在成员提交记录之前，不标记其为完成。
打开生成的 `outputs/matched_text_cases/index.html`，核对原图、文字和预测后填 `case_review.csv` 的人工字段。

## 文件分工

| Git 中的核心内容 | 留本地/团队资产包 |
|---|---|
| `multimodal_week/` 独立代码与依赖说明 | `.venv` 与本地环境 |
| `inputs/` 固定的三组验证证据、来源 commit、哈希 | 完整数据集与原图 |
| `evidence/` 压缩逐条预测、条件计数、运行记录、推理源码快照 | 编码器权重、检查点、CLIP 特征 |
| `results/` 指标、配对 CI 和审计 | `outputs/` 中间文字特征和原图案例图库 |
| `figures/` 五张可编辑矢量图及 PNG | 可分享的本地交付 ZIP，另放共享存储 |
| `cases/` 原文、预测、选择规则、检查说明；无原图 | 原图/联系表不加入这次 Git 提交 |

压缩 CSV 解压后逐字节匹配推理 manifest；分析器直接读取 `.csv.gz`。元数据和证据设置为 Git `-text`，
避免 Windows 换行转换使哈希失效。内置输入含验证文本摘录，遵守项目现有私有仓库访问范围。

## 解释边界与已发现问题

- 4,000 次 paired sample bootstrap，seed 20261125。同一次抽样用于所有模型/条件/训练 seed，
  每个模型先求每个固定检查点 F1，再求均值。不把 2,097 条 seed 重复样本当成独立样本。
- CI 条件于当前 checkpoint（用 validation 选过）、这 699 条样本和一次噪声实现；未做多重比较校正。
  没有给出“总体无差异”的等效检验，也没有 Test 结论。新 bootstrap RNG 与 midterm 旧稿不同，区间末位可能变化；点估计不变。
- 文字组 fine-tuned robustness 的 clean 概率与原 clean CSV 最大差 4.47e-7，全部标签一致。
  两份原文件保留；按 ≤1e-6 记录并接受浮点重推差异。完整逐条件检查见 audit。
- 当前 699 条没有空文字；未修改文字组 `[NO_TEXT]` 生成逻辑。将来处理缺失文字时需要文字组修复并重新定版协议。
- 新结果替代跨组文字噪声比较中的旧多模态自定义扰动数值；旧实验仍保留，不能把两套协议拼成一条曲线。
- 图片组无需额外重跑，本周复用原图片扰动证据。共享协议的全组签字仍需各组确认；采用已固定文件不代表替其他组签字。

本地分支与合入准备见 `INTEGRATION.md`；poster 可用中英文文案见 `POSTER_COPY.md`。
