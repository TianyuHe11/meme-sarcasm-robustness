# 多模态视觉扰动验证

2026年11月4日，三个正式融合checkpoint已完成8条smoke及699条Validation的完整视觉评估。
所有条件使用图片组提供的共享视觉特征；文字缓存、模型权重和0.5阈值保持不变。
本轮没有训练、调参或Test评分。

后续已补齐同 MLP 设计的图片单模态对照与 8 个案例，见
[多模态与图片 MLP 的配对对照](multimodal_visual_mlp_control.md)。
请结合该报告解释融合收益；本页保留首次与图片 linear 参考的原始比较。

English summary: all three original fusion heads passed smoke and full validation.
Clean predictions reproduce the historical labels for every validation sample.
Fusion loses less Macro F1 under some visual corruptions, but does not recover
useful minority-class performance when the image is replaced by uniform gray.
These are descriptive validation results, not a general or statistically tested superiority claim.

## 工作目录与版本

- 本地分支：`multimodal-visual-validation`，基于最新 `origin/multimodal_yi`。
- 基础commit：`1211a6399aa4f26b60f83766022111bf6120c971`。
- 新工作目录：`D:/Meme_Project/multimodal-visual-validation`。
- 原工作目录 `D:/Meme_Project/meme-sarcasm-robustness` 保持 `multimodal-baseline`，未切分支或改动源码。
- 没有推送远程分支、创建PR或合并main。
- 原始数据目录仍是 `D:/MemeProject/data/MMSoc_Memotion_exported`，只读使用。

模型仍是冻结DistilBERT first-token 768维与冻结CLIP pooler_output 768维，
分别L2归一化后按text、image顺序拼接，再经过1536到512到2的MLP。
没有修改已有训练、预处理或模型实现。

## 本地资源与校验

必要文件已保存在Project目录，无需再次访问云盘即可重放本次评估。
本机资源目录和来源清单见 `D:/Meme_Project/Assets/multimodal_yi/README.md`。

三个正式头的SHA256均匹配 `docs/checkpoints_manifest.csv`。文字验证缓存SHA256
与原始seed 42训练配置记录一致，三个seed复用同一份文字缓存。
seed 43、44的历史指标、配置、预测和日志是从团队云盘下载的原始文件，没有重建或填造分数。

本轮用现有Python 3.12.1环境执行，PyTorch 2.11.0+cu128、Transformers 5.18.0，
分类头推理设备为CPU，float32，无autocast。没有安装或升级原环境的依赖。
图片组共享特征的提取设备为MPS，所有视觉条件包括clean均来自同一批提取。

## 视觉协议

使用原交接包 `visual_v1_proposed`，扰动seed为2026。处理顺序为官方CLIP resize及
center crop到224乘224，随后在RGB像素上施加扰动，再进行通道归一化。

- 模糊sigma为1、2、4像素，核大小7、13、25，reflect padding。
- 遮挡比例为10%、25%、40%，位置由sample_id和扰动seed确定，填充RGB128。
- gray为整张RGB128图片经过CLIP，不是图像特征置零或删除分支。
- 外部文字不变，不重跑OCR。

原包的 `proposed_unconfirmed` 状态与指纹保持原样。本轮是按用户授权开展的本地验证，
不能把运行成功写成两组已经共同签署了协议确认。

## clean核对

| seed | 历史Macro F1 | 本轮Macro F1 | 699条标签不一致数 | 最大概率绝对偏移 |
|---|---:|---:|---:|---:|
| 42 | 0.533637 | 0.5336372734 | 0 | 0.016285 |
| 43 | 0.531473 | 0.5314725168 | 0 | 0.027424 |
| 44 | 0.544058 | 0.5440583491 | 0 | 0.009427 |

Macro F1差异仅为历史指标保留六位小数造成的舍入差，三个seed均通过0.01门槛。
但概率不是逐位一致。历史使用CUDA图片缓存，本轮使用共享MPS缓存，运行环境也不同；
已观察到概率偏移，不能声称概率完全复现或将偏移完全归因于某一种硬件设置。
所有扰动下降量都以本轮同一缓存来源的clean为参照，不将历史概率偏移当作扰动效应。

## 三种子结果

以下为均值与样本标准差，ddof为1。下降量等于同一种子的clean减扰动后分数。

| 条件 | 图片线性头Macro F1 | 融合MLP Macro F1 | 图片下降 | 融合下降 |
|---|---:|---:|---:|---:|
| clean | 0.5299 ± 0.0031 | 0.5364 ± 0.0067 | 0 | 0 |
| blur sigma1 | 0.5034 ± 0.0122 | 0.5136 ± 0.0064 | 0.0265 | 0.0228 |
| blur sigma2 | 0.4599 ± 0.0119 | 0.5185 ± 0.0064 | 0.0700 | 0.0179 |
| blur sigma4 | 0.4635 ± 0.0072 | 0.4681 ± 0.0067 | 0.0663 | 0.0683 |
| occlusion10 | 0.5110 ± 0.0126 | 0.5289 ± 0.0138 | 0.0189 | 0.0074 |
| occlusion25 | 0.4958 ± 0.0125 | 0.5406 ± 0.0070 | 0.0341 | -0.0042 |
| occlusion40 | 0.5109 ± 0.0165 | 0.5289 ± 0.0173 | 0.0189 | 0.0075 |
| gray | 0.4349 ± 0.0000 | 0.4348 ± 0.0019 | 0.0949 | 0.1015 |

灰图条件下，三个融合模型在161条class 0样本中分别只正确识别0、0、1条。
融合的class 0 F1均值为0.0039，不能认为外部文字分支成功替代了图片。
在clean、三档模糊和三档遮挡条件下，融合的class 0 F1均值均低于图片线性头，不能把整体Macro F1优势
解释为少数类问题得到解决。

模糊sigma2和若干遮挡条件下，融合的Macro F1下降较小。sigma4和gray则没有这种优势。
occlusion25均值略高于clean属于观察结果，不证明遮挡具有因果上的改善作用。
不同遮挡强度不严格嵌套，曲线无需单调。所有结果目前只针对固定验证集和一个扰动seed。

图片线性头与融合MLP容量不同。本表比较的是团队实际基线，不是严格隔离文字贡献的
容量匹配消融。后续可在同样共享缓存上评估已有image-only MLP头。
本轮没有进行显著性检验，也不根据这些Validation结果调整模型或阈值。

随机图片替换只作无标签诊断，融合预测翻转率均值为0.3267，标准差0.0490，
概率绝对变化均值为0.2945。替换可能改变meme含义，不报告原标签下的替换F1作为准确性结论。
模糊和遮挡也可能破坏图片内嵌文字，不能将效果归因于背景视觉信息。

## 结果文件与独立核验

运行根目录为 `outputs/multimodal_visual/visual_v1_20261104/`。

- `smoke/`：8条真实样本，仅验证流程，不是正式成绩。
- `validation/`：699条，8条件乘3seed。`manifest.json` 中completed为true、smoke为false、clean_reference_passed为true。
- `validation/predictions/`：24份扩展预测，每份699行。
- `validation/predictions_shared/`：24份共享7列预测，与扩展预测的公共字段逐项相同。
- `validation/aggregate.csv` 与 `image_multimodal_comparison_summary.csv`：三种子汇总。
- `validation/asset_verification.json`：新增运行入口对原始checkpoint和文字缓存的校验记录。
- `validation/analysis/audit.json`：独立混淆矩阵公式复算通过，核对24组指标、8组聚合及74个原始输出文件哈希。
- `validation/analysis/verified_comparison.csv`：独立复核的对比表。
- `validation/analysis/historical_clean_prediction_drift.csv`：历史概率偏移，三个seed均无标签翻转。
- `validation/analysis/visual_macro_f1_comparison.png` 与 `visual_f1_0_comparison.png`：对比曲线。
- `preflight.log`、`smoke.log`、`validation.log`：本次执行日志。

这些新增实验输出和大文件受现有gitignore保护，不会自动进入GitHub。
原适配器的manifest只覆盖其原始输出，新增加的独立审计与图表放在analysis中，不改写原manifest。

## 本机离线复现

在新工作目录中打开PowerShell，设置本机路径。输出RunId必须全新，脚本拒绝覆盖。

```powershell
$Python = 'D:\Meme_Project\meme-sarcasm-robustness\.venv\Scripts\python.exe'
$Bundle = 'D:\Meme_Project\Reviews\visual_handoff_20261103_review_20261104\multimodal-visual-handoff-20261103 3'
$DataDir = 'D:\MemeProject\data\MMSoc_Memotion_exported'

.\scripts\run_visual_validation.ps1 -Python $Python -Bundle $Bundle -DataDir $DataDir -RunId visual_v1_my_check
```

入口依次做资产检查、真实smoke、完整验证。任一步失败即停止，保留错误记录，不改阈值或放宽clean门槛。
只做smoke时加 `-SmokeOnly`。没有本机环境时，按仓库README建立自己的环境，并将Python参数替换为其解释器。

完整成功后生成独立审计与图表，analysis目录同样必须不存在：

```powershell
& $Python -X utf8 -m scripts.summarize_visual_validation --run-dir 'outputs/multimodal_visual/visual_v1_my_check/validation' --bundle $Bundle --data $DataDir
& $Python -X utf8 -m unittest discover -s tests -p test_visual_handoff_guards.py -v
```

本轮另外通过4项已有模型测试，涵盖归一化与拼接顺序、分类头迁移、文字池化和图片checkpoint加载。
这不代表运行了仓库所有API或部署测试。

## 下一阶段

先共同确认协议并检查案例，再补同结构图片MLP的受控对照，判断噪声下的差异是否仍存在。
随后接入文字组的文字扰动，复用本轮模型与评估约定。不因某个Validation条件较好就立即换模型，
也不在当前阶段打开Test做模型选择。
