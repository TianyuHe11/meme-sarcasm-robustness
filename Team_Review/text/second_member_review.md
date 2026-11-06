# Text baseline: second-member artifact checks / 文字基线交付文件验收

后续进展：已另行完成 MPS 训练及 checkpoint 重载评估，详见 [reproduction_report.md](reproduction_report.md)。2026-11-05 已完成 32 例人工案例复核，详见 [manual_review_second_member.md](manual_review_second_member.md)。本页保留的是先前文件一致性验收的范围和证据；下文“尚未重新训练”指本页记录的验收阶段。

- 日期：2026-10-21（America/Los_Angeles）。
- 被检查的提交：`f59b0938e9479365df1f5d1b76f5cca15beadf13`。
- 工作分支：`text-second-member-review`。
- 执行方式：Agent 根据用户指令运行检查并整理记录；用户人工案例复核尚未进行，本记录不代表用户已完成署名审查。
- 范围：将队友提交的预测、配置、日志和案例表与本地数据对照，独立重算指标。这不是重新训练或 checkpoint 推理复现。
- 机器可读的检查证据：[second_member_checks.json](second_member_checks.json)，包含各输入文件及检查脚本的 SHA-256。

## 结论 / Result

**PASS：现有交付文件与这份本地数据在下列检查中一致。** 没有发现样本 ID、真实标签、阈值分类、汇总分类指标、32 条案例文字或配置方面的不一致。

| 检查 | 结果 |
|---|---|
| 数据行数 | Train 5,593；Validation 699；Test 700，与团队约定一致 |
| ID 与划分 | 各划分无空 ID 或重复 ID；三个划分的 ID 集合互不重叠；`split` 字段正确 |
| 标签 | 二分类值合法，且与 `sarcasm` 到 `sarcasm_binary` 的约定映射一致 |
| 空文字 | Train 1 条、Validation 0 条、Test 3 条；与此前团队记录一致。此处检查原始表，不声称实际运行了 Dataset/tokenizer |
| Validation 预测 | 699 条唯一 ID，与本地 Validation ID 集合完全相同；每条 `true_label` 与元数据一致 |
| 概率与输出 | 概率均为有限值且在 [0,1]；所有预测符合 `probability_1 >= 0.5`；model/split/seed 字段与保存的设置一致 |
| 配置 | `configs/text_baseline.json` 与 `Team_Review/text/config.json` 解析后的值一致；虽有排版差异，参数相同 |
| 分类指标 | 独立重算的准确率、两类 precision/recall/F1、Macro-F1 与提交值一致，绝对容差 `1e-12` 仅用于文件数值比较 |
| 训练日志 | 3 个 epoch 与配置一致；第 3 个 epoch 的 Macro-F1 最高；其分数、准确率及 Validation loss 与提交的指标一致 |
| 32 条案例 | 32 个唯一 ID，四类各 8 条；逐条文字与元数据一致，标签/概率与预测表一致，类别及 `correct` 字段正确，备注非空 |
| 混淆矩阵图片 | Agent 视觉核对已有 PNG，轴标签和四个格子的数值与独立统计一致；此项不是检查脚本自动识图的结果 |

部分案例的概率小数位与预测表略有不同，差值在 `1e-12` 内且不影响分类。未改写这些原始文件。

## 独立重算的结果 / Recomputed classification results

| 指标 | 重算值 |
|---|---:|
| Macro-F1 | 0.4820297175677235 |
| Accuracy | 0.586552217453505 |
| Class 0 precision | 0.21428571428571427 |
| Class 0 recall | 0.2981366459627329 |
| Class 0 F1 | 0.24935064935064935 |
| Class 1 precision | 0.7621052631578947 |
| Class 1 recall | 0.6728624535315985 |
| Class 1 F1 | 0.7147087857847977 |

| 真实类别 / True label | 预测 0 | 预测 1 |
|---|---:|---:|
| 0：无讽刺 | 48 | 113 |
| 1：有讽刺 | 176 | 362 |

Class 0 的弱表现确实存在于逐条预测中：161 条真实 class 0 中，48 条判对，113 条被判为 class 1，recall 约 29.8%。这项检查确认了现象，尚未判断其原因，也不能据此评价某种新训练方案的效果。

## 怎样重复检查 / Re-run

在仓库根目录执行，使用用户指定的解释器：

```bash
/usr/local/bin/python3 scripts/verify_text_artifacts.py
```

脚本仅需 Python 标准库。输入缺失、数据或结果不一致时返回退出码 1，通过时返回 0。可通过 `--data-dir` 指定另一个包含三个划分的数据根目录。若需保存新证据，用一个尚不存在的输出路径，例如：

```bash
/usr/local/bin/python3 scripts/verify_text_artifacts.py --output /tmp/text_checks_rerun.json
```

`--output` 拒绝覆盖已有文件。本次保存的证据文件不需要删除或覆盖。

也运行了仓库原有的共享预测检查器，结果为 `PREDICTIONS OK`：

```bash
/usr/local/bin/python3 -m scripts.verify_predictions Team_Review/text/predictions_validation.csv --data_dir data/MMSoc_Memotion_exported
```

运行环境：Python 3.12.4，macOS 14.8.9，arm64。此阶段不使用训练框架，不加载预训练模型。

## 检查器的失败场景验证 / Failure-path checks

在临时目录复制结果材料，分别制造以下错误；原始数据和交付文件保持原样。五项均符合预期：

| 临时修改 | 观察到的结果 |
|---|---|
| 翻转一条预测记录的真实标签 | 退出码 1，报告与元数据标签不一致 |
| 翻转一条预测类别、保持概率不变 | 退出码 1，报告与阈值规则不一致 |
| 改写一条案例文字 | 退出码 1，报告与元数据文字不一致 |
| 将记录的 Macro-F1 改为 NaN | 退出码 1，拒绝该指标 |
| 指定已存在的证据输出文件 | 退出码 1，原文件内容保持不变 |

## 当前证据的边界 / Outstanding verification

- 尚未重新训练，也未加载队友 checkpoint；不能确认提交预测是否由当前代码和某个具体 checkpoint 生成。
- 预测表不包含完整文字，仅能逐条核对其中的 ID 和标签；文字内容直接对照覆盖了案例表中的 32 条。
- 数据哈希用于标识本次使用的数据。没有队友提供的原始数据哈希，无法据此证明双方完整数据字节相同。
- Validation loss 只与已有日志相互核对；无法由预测 CSV 重算 loss，也无法核验记录的训练耗时。
- 对案例只检查了字段一致性和备注存在；备注对讽刺、OCR、视觉上下文及模型错误原因的解释，仍待人工复核。
- Test 只读取元数据做完整性检查，没有生成 Test 预测或计算 Test 模型分数。
- 本阶段尚未进行训练/评估代码的完整审查或改进实验。

下一步：从已有 16 条错例中选取 class 0 和 class 1 各 4 条进行案例复核，并保留用户最终判断栏。
