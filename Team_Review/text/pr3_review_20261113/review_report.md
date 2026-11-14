# PR #3 审阅报告：文字组鲁棒性与冻结基线

- 审阅对象：`text-model-week-2` @ `3a49aa8`（基于 main `4a8cb4a`），作者 Leander Lu
- 审阅人：Anxiao Pang (Pax-pi)，AI 辅助
- 审阅及重训日期：2026-11-12；报告更新：2026-11-13
- 环境：`csci566-text-lock`（Python 3.12.4，torch 2.11.0，transformers 5.18.0，pandas 3.0.6），在独立 worktree 中检查源码，并用 MPS 完成一次新版微调模型的完整训练、checkpoint 重载评估和预测校验。新训练输出单独保存；鲁棒性核验覆盖文本生成与已保存结果。

核验入口和材料说明见 [README](README.md)，本轮机器检查结果见 [verification_20261113.json](verification_20261113.json)。JSON 列出机器检查项目和输入文件 hash。

标注说明：**【运行验证】** 表示执行检查所得结果，**【读代码】** 表示源码分析。检查由 Agent 协助执行；各项证据的来源和复核范围见下表。

---

## 证据状态（2026-11-13）

指标和扰动检查由 Codex 协助执行，复核者已确认 B1–B3 三条主要意见。

| 状态 | 内容 | 范围与限制 |
|---|---|---|
| 本轮重新计算 | 参考、三次旧版本地重训及一次新版本地重训的混淆矩阵、两类 P/R/F1、Accuracy、Macro-F1 | 从 5 份逐样本预测计算；699 个唯一 ID、真实标签与本地 Validation 一致，阈值 0.5 一致，保存的指标与重算一致 |
| 本轮重新计算 | 新版重训与参考的预测差异 | 581 条相同、118 条不同；参考正确而新版错误 44 条，反向 74 条 |
| 本轮读取历史执行证据 | 11 月 12 日新版微调训练、clean 评估及预测校验 | 历史日志明确使用 MPS；训练、评估和预测校验退出 0，旧数据验证入口退出 1 |
| 本轮运行核验，复核者认可 | B1：空输入及占位符的扰动行为 | 固定 ID x、seed 2026、10% 条件；None、空串、纯空白和占位符均在字符扰动中被修改 |
| 本轮逐行计数，复核者认可 | B2：原文等于扰动后文字的数量 | 词删除 5/10/20% 为 256/53/9；两种字符扰动各为 8/1/0。建议披露数量，不要求改变算法 |
| 本轮文件及代码核验，复核者认可 | B3：鲁棒性结果缺少完整条件字段 | 错误分析表直接检查表头；逐条件预测的字段依据生成代码判断 |
| 本轮运行核验 | 6,291 条扰动文本及样本对齐 | PR 3a49aa8，Python 3.12.4，seed 2026；九条件各 699 条，无重复，原文及标签与本地 metadata 一致，顺序一致；重生成 0 差异，乱序及干扰全局 random 后仍 0 差异 |
| 此前 Agent 记录，本轮未重新执行 | 完整鲁棒性指标、下降量、change_type、三个冻结 seed 汇总及 README 数字的独立重算 | 依据历史审阅记录，本轮核验脚本未覆盖 |
| 尚未执行 | 全部扰动条件的模型推理、冻结三 seed 重训、跨 Python 版本核验及 PNG 视觉检查 | 本轮核验范围之外 |
| 推测，尚未隔离验证 | train_generator 对新旧训练预测差异的贡献 | 打乱顺序改变有代码依据，但没有单变量对照，不能确定唯一原因 |

五份原文 Validation 结果如下。以 label 1（讽刺）为正类；实际 label 0 均为 161 条、label 1 均为 538 条。各次本地训练均为微调 seed 42，不是独立三 seed 实验。

| 运行 | TN | FP | FN | TP | 预测 0 | 预测 1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 队友旧微调参考 | 48 | 113 | 176 | 362 | 224 | 475 | 0.482030 |
| 本地旧版原环境 1 | 38 | 123 | 146 | 392 | 184 | 515 | 0.482415 |
| 本地旧版同环境 2 | 38 | 123 | 145 | 393 | 183 | 516 | 0.483330 |
| 本地旧版锁环境 | 38 | 123 | 146 | 392 | 184 | 515 | 0.482415 |
| 本地新版锁环境 | 32 | 129 | 130 | 408 | 162 | 537 | 0.478606 |

## 1. 结论

**建议：Comment。**

理由：

- 本轮核验确认五份 clean 预测的分类指标与保存值一致，且 6,291 条扰动文本可逐条重生成。其余鲁棒性指标及汇总的一致性结论来自此前 Agent 审阅记录。
- 新版微调模型重训的 Validation Macro-F1 为 0.478606，与参考 0.482030 相差 −0.003424，满足 D11 的绝对差不超过 0.01；但 118/699 条预测不同，class 0 F1 为 0.198142。
- 有三件事建议在合并前或者交给多模态组之前定下来（见 2.2 的 B1、B2、B3）。它们都不改变现在的 Validation 数字，改起来也小，所以不到 Request changes 的程度。

---

### 新版微调模型独立重训（11 月 12 日）【运行验证】

代码为 `3a49aa8`，使用已有锁版本 Conda 环境、MPS、seed 42、完整微调、batch 16、最大长度 128、学习率 `1e-5`、3 epochs、阈值 0.5。使用的是此前已配置的锁版本环境。独立 worktree 中设置 `MEMOTION_DATA_DIR`，运行：

```bash
python -m src.text.train --config configs/text_finetuned.json --run_id distilbert_finetuned_reproduction_seed42 --seed 42
python -m src.text.evaluate --run_id distilbert_finetuned_reproduction_seed42
python -m scripts.verify_predictions outputs/text/distilbert_finetuned_reproduction_seed42/predictions_validation.csv --data_dir "$MEMOTION_DATA_DIR"
```

三步日志均记录退出码 0；训练日志明确显示 `Using device: mps`。最佳 checkpoint 为 epoch 3，训练循环用时 262.09 秒；重载后生成 699 条预测，校验为 `PREDICTIONS OK`。

| 指标 | 参考结果 | 新版重训 |
|---|---:|---:|
| Validation Macro-F1 | 0.482030 | 0.478606 |
| Accuracy | 0.586552 | 0.629471 |
| Class 0 F1 | 0.249351 | 0.198142 |
| Class 0 Recall | 0.298137 | 0.198758 |
| Class 1 F1 | 0.714709 | 0.759070 |

- 达到 D11 的 Macro-F1 容差，但与参考有 118/699 条分类不同；相对 10 月 21 日旧代码本地第一次重训，有 120/699 条不同。
- 新增的 `train_generator` 会改变 DataLoader 的打乱顺序，是需要关注的实现差异。但此次未做只切换该项的消融对照，不能确定它是全部预测差异的唯一原因。
- 以上是一次 seed 42 重训，不是多 seed 稳定性评估，也没有重新训练三个冻结基线。
- **数据验证入口失败需单列：**同一日志中 `python src/verify_dataset.py` 因硬编码相对数据路径而 `FileNotFoundError`，退出码为 1；驱动脚本没有遇错停止，后续训练和评估仍成功。应改用支持数据目录参数的共享验证入口，或修复旧入口；共享入口的补跑结果不在此份日志中。

证据：[运行日志](reproduction/repro.log)、[配置](reproduction/config.json)、[训练信息](reproduction/training_info.json)、[指标](reproduction/metrics_validation.json)、[预测比较](reproduction/comparison.txt)。

## 2. 发现

### 2.1 影响结果正确性

已核验的分类预测和 Macro-F1 一致；完整鲁棒性推理不在此次核验范围内。日志 loss 的汇总限制见 2.4。

### 2.2 影响可复现或可用

**B1. `[NO_TEXT]` 占位符本身会被扰动** 【运行验证】

- 位置：`src/text/perturbations.py:206-212`（空文本先换成 `[NO_TEXT]`，再照常扰动）
- 证据：`perturb_text("", "x", "char_delete", 0.1)` 得到 `[NO_TEX]`，20% 得到 `[NOEXT]`；字符替换 10% 得到 `[0O_TEXT]`。词删除不受影响（只有 1 个词）。
- 影响：Validation 里空文本是 0 条，所以**现在提交的结果不受影响**。但 Test 有 3 条空文本，Train 有 1 条（我只数了 metadata 里的空文本行数，没有用 Test 做任何评估）。最后在 Test 上做鲁棒性评估时，这 3 条会变成一个既不是原文也不是占位符的字符串，多模态组用同一规则也会遇到。
- README 第 369 行只写了"扰动后变空则写 `[NO_TEXT]`"，没说输入本来就是占位符时怎么办，协议 JSON 的 `empty_text_handling` 也没说。
- 建议：先把 `None`、空字符串和纯空白规范化成 `[NO_TEXT]`；若规范化后的输入为该标记，直接返回 `[NO_TEXT]`，不再施加扰动，并在协议里写明。当前 Validation 原文既没有空文本，也没有字面值 `[NO_TEXT]`，所以仅修改此分支不会改变现有 `corrupted_validation_text.csv`。

**B2. 短文本在低比例下完全没被扰动，但结果里看不出来** 【运行验证】

- 位置：`src/text/perturbations.py:43-55`（`round(count * rate)` 结果为 0 时原样返回）
- 证据（699 条 Validation 里扰动后和原文完全相同的条数）：

  | 扰动 | 5% | 10% | 20% |
  |---|---:|---:|---:|
  | 词删除 | 256（36.6%） | 53 | 9 |
  | 字符删除 / 字符替换 | 8 | 1 | 0 |

  文本的词数中位数是 13，10 个词以内的文本在 5% 下一个词都不删。提交的 error analysis 里，这些没变的行预测也没变（翻转数 0，概率差 0），这一点是自洽的。
- 影响：本轮直接统计确认，5% 词删除条件下有 256/699 条文字未变化。这符合约定的取整规则，不构成算法错误。字符和词的比例分母不同，相同名义比例不代表相同的信息损失，也不保证每条样本实际被修改。应披露未变化数量，帮助解释性能变化；不能据此认定词删除结果无效，或把全部性能差异归因于未变化样本。
- 建议：不需要改算法。在 `robustness_summary.csv` 里加一列 `n_unchanged`（或者在 README 表格旁边注明），让读者和多模态组知道这件事。

**B3. 鲁棒性预测结果缺少团队规定的字段** 【运行验证 + 读代码】

- 位置：`src/text/evaluate_robustness.py:359-367, 612-620`；`src/text/analyze_robustness_errors.py:85-92, 209-217`
- 证据：
  - 生成代码显示，每个条件的 `predictions_<condition>.csv` 只有 7 个基础字段；文件名包含扰动类型和比例，不包含扰动 seed【读代码】。逐条件预测文件未随 PR 提交；扰动 seed 可在协议及扰动文本表中查到，但预测表本身没有携带。
  - 提交的 `*_error_analysis.csv` 有 `condition, perturbation, rate`，但没有 `model_name, split, seed`，也没有扰动 seed【运行验证：检查了列名】。
  - 命名也不统一：协议 JSON 用 `perturbation_seed`，CSV 和命令行用 `perturb_seed`；团队规则写的是 `perturbation_seed` 和 `severity`。
- 影响：按团队规则，每条鲁棒性预测要带 `perturbation, severity(rate), perturbation_seed`。现有预测生成代码及已提交错误分析表没有同时携带基础 7 字段和完整扰动条件，汇总时需要结合文件名、配置或协议补齐。并非条件信息全部丢失，也不意味着当前 F1 算错；问题是输出不够自包含，增加了后续对齐的出错机会。
- 建议：在 `evaluate_robustness.py` 写每个条件的预测时加上这三列，`analyze_robustness_errors.py` 把 `model_name, split, seed, perturbation_seed` 带过去；列名和团队规则对齐（或者在 README 里写明 `rate` 就是 severity）。

**B4. README 没有给出复现冻结基线和鲁棒性结果的命令，也没说 "finetuned_reference" 是哪个 run** 【读代码 + 运行验证】

- 位置：`Team_Review/text/README.md:116-137, 497-518`
- 证据：
  - README 里只有微调模型的训练和评估两条命令。冻结模型三个 seed 的训练、`evaluate_robustness`、`analyze_robustness_errors`、`plot_robustness`、`summarize_frozen_runs` 都没有命令。
  - `summarize_frozen_runs.py:7-11` 把 run 名写死成 `distilbert_frozen_seed42/43/44`，所以训练时 `--run_id` 必须恰好是这几个名字，README 没写。
  - 提交的文件叫 `finetuned_reference_*` 和 `frozen_seed42_*`，但脚本实际输出的是 `robustness_summary.csv` 等固定名字，是手工改名复制过来的，README 只说了"selected artifacts are also copied"。
  - 参考 checkpoint 在本地的目录叫 `20261008_distilbert_frozen_seed42`，但它的 `config.json` 里 `freeze_encoder` 是 `false`【运行验证：看了本地目录】。也就是说微调参考模型放在一个名字带 "frozen" 的目录里，照 README 找不到它。
- 我确认过五个脚本的 `--help` 都能正常运行，README 里已有的两条命令参数也和 argparse 一致【运行验证】。其中微调训练和 clean 评估随后已完整执行成功；冻结模型训练及鲁棒性推理、分析、画图的完整流程未重跑。
- 建议：README 加一节"复现命令"，按顺序列出全部命令，并写明 `finetuned_reference` 对应的 run 目录，以及从 `outputs/` 到 `Team_Review/` 的改名对应关系。

**B5. `Team_Review/README.md` 里的命令指向已被删除的文件** 【运行验证：grep】

- 位置：`Team_Review/README.md:160-163, 207, 213, 232, 328-330`
- 证据：这个文件不在本次 PR 的改动里，但它还写着 `python src/train.py`、`python src/evaluate.py`、`src/dataset.py`、`src/model.py`。这个 PR 把这些文件移到了 `src/text/` 并删掉了 `src/evaluate.py`，合并后这些命令都会失败。
- 建议：同一个 PR 里把这几处改成 `python -m src.text.train ...`，或者加一句指向 `Team_Review/text/README.md`。这个文件可能属于负责人或其他组，改之前先确认归属。

**B6. 评估脚本自己重新生成扰动文本，没有读交给多模态组的那份 CSV** 【读代码 + 运行验证】

- 位置：`src/text/evaluate_robustness.py:499-515`（重新生成）、`694-704`（写到 run 目录下）
- 证据：我用 `perturbations.py` 重新生成了全部 6291 条，和提交的 `corrupted_validation_text.csv` 逐条相同；两份 error analysis 里的 `perturbed_text` 也和它逐条相同【运行验证】。所以**现在两边确实是同一份文本**。
- 风险：这种一致靠的是 Python `random.sample` 和 `random.choice` 在不同版本下行为相同，官方并不保证这一点。如果多模态组或者之后有人在别的 Python 版本上重新生成，可能得到不同文本而没有任何报错【读代码推断，没有在其他版本上试】。
- 建议：让评估脚本加一步校验，生成后和 `Team_Review/text/robustness/corrupted_validation_text.csv` 比对，不一致就报错；或者在 README 里要求多模态组直接读 CSV，不要重新生成（README 第 526-528 行已经接近这个意思，可以说得更明确）。

**B7. `--overwrite` 不清理旧文件，而且配置在训练开始前就被覆盖** 【读代码】

- 位置：`src/text/train.py:97-105, 129-138`
- 推断：带 `--overwrite` 重新训练时，新的 `config.json` 会立刻写入，但旧的 `best_model.pt`、`metrics_validation.json`、`predictions_validation.csv` 和整个 `robustness/` 目录都还在。如果训练中途失败，或者训练完没有重新跑评估和鲁棒性脚本，目录里就是新配置配旧结果，看不出来。
- `evaluate_robustness.py` 也没有覆盖保护：换一个 `--perturb_seed` 重跑会直接覆盖原来的结果。
- 建议：`--overwrite` 时先删掉已知的输出文件和 `robustness/`，或者至少打印警告。不带 `--overwrite` 时的保护是正确的。

**B8. 测试文件和多模态组的分支同名** 【运行验证】

- `tests/test_text_perturbations.py` 在 `origin/multimodal_yi` 上也存在，内容完全不同（那边是 `unittest`，导入 `src.evaluation.text_perturbations`）。整合时可能产生同路径文件冲突，需核对实际合并方式。
- 另外：这个测试文件用 `python tests/test_text_perturbations.py` 运行会报 `ModuleNotFoundError: No module named 'src'`，要用 `python -m tests.test_text_perturbations` 才行；锁版本环境里没有装 pytest；项目里图片组的约定是 `python -m unittest discover -s tests`，这个文件里没有 `TestCase`，所以按约定跑不会执行任何测试。
- 建议：改名（比如 `test_text_perturbations_textgroup.py`，或者两组商量），并改成 `unittest.TestCase`。该测哪些性质见第 4 节。

### 2.3 小问题

**C1. `round()` 是"四舍六入五成双"** 【运行验证】
`src/text/perturbations.py:54`。10 个单位 × 5% = 0.5 → 0；30 × 5% = 1.5 → 2；50 × 5% = 2.5 → 2。协议只写了 `round(rate * eligible_count)`，别人用其他语言或者按"四舍五入"的直觉实现会得到不同的数量。建议在协议里写明是 Python 内置 `round`（half-to-even）。不要改实现，改了会让已提交的文本变化。

**C2. 字符替换可能只改了大小写，对 uncased 模型等于没改** 【运行验证】
`src/text/perturbations.py:10-13, 137-146`。替换字符保证和原字符不同，但 `A` 可以被换成 `a`。模型是 `distilbert-base-uncased`，分词时会转小写。实测 20% 档 9683 次替换里有 161 次（1.7%）只改了大小写；5% 档有 2 条、10% 档有 1 条样本因此实际没有任何变化。影响很小，建议在协议里注明，或者排除时不区分大小写（后者会改变已提交的文本，需要重新生成）。

**C3. 词删除会顺带压缩空白，但只在删了词的时候** 【运行验证】
`src/text/perturbations.py:165, 172-173, 189-191`。删了至少一个词时，结果用单个空格重新拼接，原文里的连续空格和换行都没了；一个词都没删时返回原文，空白保持不变。Validation 里有 92 条原文带连续空白。对 DistilBERT 分词没有影响，但交给多模态组的文本在这一点上不统一。协议里没有写。

**C4. 随机种子的键里直接用 `f"{rate}"`** 【运行验证】
`src/text/perturbations.py:22-27`。`0.1` 和 `0.10` 得到同一个键，没问题；但 `np.float32(0.1)` 会变成 `0.10000000149011612`，整数或字符串形式的比例也会得到不同的键，于是生成不同的扰动而不报错。建议在入口检查 `rate` 是 Python `float` 或先 `float()` 再校验是否在允许的比例列表里。**不要改键的格式**，否则已提交的文本会全部变化。

**C5. `model_name` 对冻结和微调模型都是 `"distilbert"`** 【运行验证】
`src/text/evaluate.py:438, 491`；`src/text/evaluate_robustness.py:364`。提交的四份预测 CSV 里 `model_name` 都是 `distilbert`，拼表后分不出是哪个模型。`config.json` 里已经有 `encoder_mode`，可以用它拼成 `distilbert_frozen` / `distilbert_finetuned`。改之前请确认 `scripts/verify_predictions.py` 对 `model_name` 有没有限制（我跑了它，四份文件现在都是 `PREDICTIONS OK`）。

**C6. 模型 ID 和 revision 在 `model.py` 里写死，分词器却读配置** 【读代码】
`src/text/model.py:6-8, 16-19`；`src/text/train.py:174-177`。现在两边的值相同。如果以后只改了配置，分词器和编码器会不一致而不报错。

**C7. `config.json` 里的 `data_source` 没有记录实际路径** 【读代码】
`src/text/train.py:117-121`。没传 `--data_dir` 时写的是字符串 `"MEMOTION_DATA_DIR"`，不是环境变量的值。

**C8. `configs/text_baseline.json` 和 `configs/text_finetuned.json` 内容完全相同** 【运行验证】
`src/text/train.py:30` 的默认配置是 `text_baseline.json`，也就是微调配置，但 README 把冻结模型叫做 "formal baseline"。不传 `--config` 会训练出微调模型，容易混。

**C9. 三 seed 汇总的标准差是样本标准差（ddof=1），没有注明** 【运行验证】
`src/text/summarize_frozen_runs.py:164-218`。Macro-F1 的 std：ddof=1 是 0.01076（和提交的一致），ddof=0 是 0.00879。README 没有引用 std，但 CSV 里有，建议在表头或 README 里写明。另外这个脚本直接写入被 git 跟踪的 `Team_Review/text/`（第 235-248 行），和其他脚本写到 `outputs/` 的做法不一样，重跑会直接改动已提交的文件。

**C10. 画图** 【读代码】
- `src/text/plot_robustness.py:275-289`：按类别 F1 的图把 10 个条件用一条线连起来，跨了三种不同的扰动，线的走势没有意义，用分组柱状图或三个子图更合适。
- 第 4 行直接 `import matplotlib.pyplot`，没有设后端，无显示环境下需要 `MPLBACKEND=Agg`，README 没提。
- Macro-F1 图的纵轴自动缩放，微调模型 ±0.02 的波动看起来会很大。这和已知问题第 4 条有关，只是提一下。

**C11. 评估脚本里的硬编码** 【读代码】
- `src/text/evaluate_robustness.py:711-781`：协议 JSON 里的比例和扰动列表是重新写了一遍的字面量，没有引用第 33-43 行的常量，以后改一处容易漏另一处。
- 第 478-481 行条件名用 `int(rate * 100)`，对 5/10/20 没问题，但 `int(0.29 * 100)` 是 28。
- `analyze_robustness_errors.py:113-123` 的条件列表也是写死的；第 241-246 行按比例匹配文本用的是 left merge，如果匹配不上会得到空文本而不报错（提交的文件里没有空值，我检查过）。

**C12. README 的标题** 【读代码】
`Team_Review/text/README.md:1` 的一级标题是 "Fine-Tuned DistilBERT Independent Reproduction"，但整个文件其实是文字组的总说明，前 215 行是给复现者的模板。建议换个总标题，或者把复现模板拆成单独的文件。

### 2.4 解释限制【读代码】

- 日志中的 loss 按 batch 样本数汇总，通常不等于全数据统一归一化的加权 CE，解释时需留意；这不影响预测、F1 或按 Macro-F1 选择 checkpoint【读代码】。
- **合成扰动不保证语义不变。** 删除否定词或关键内容可能改变原意。实验保持原标签，是对受损输入的压力测试；不能把所有性能下降都解释成对语义等价输入的不稳定，也不因此修改或删除标签。

### 2.5 对"已知问题"的补充

只写有新证据的。

- **已知问题 1（README 第 294 行的"reproduced"）**：我确认了提交的 `predictions_validation.csv` 和鲁棒性评估里的 clean 预测标签完全相同，概率最大相差 4.5e-7【运行验证】。这支持你的判断：这句话说的只是"用新评估脚本重新评估旧 checkpoint"。建议区分旧 checkpoint 的重评估和独立重训，例如："Re-evaluating the original checkpoint matched its recorded metrics. An independent seed-42 retraining of the refactored code reached Macro-F1 0.478606 (reference 0.482030), within D11 tolerance, with 118/699 predicted labels differing." 新增 `train_generator` 改变打乱顺序，但其对差异的因果贡献尚未通过单项对照确认。
- **已知问题 4 和 5（预测分布的偏移）**：从提交的 error analysis 算出"预测为讽刺"的比例【运行验证】：
  - 冻结 seed 42：clean 约 0.69 → 字符删除 20% 是 0.092，字符替换 20% 是 0.062。
  - 微调模型：clean 约 0.68 → 字符删除 20% 是 0.821，字符替换 20% 是 0.508。两种字符扰动把预测往**相反方向**推。字符删除 20% 下 Macro-F1"提高"到 0.5033，同时预测为 1 的比例升到 0.82，这和 README 第 493 行"prediction redistribution"的说法一致，可以把这个比例直接写进 README 作为依据。

---

## 3. 确认没问题的检查项

### `perturbations.py` 对照协议

- [x] 随机性只由 `(seed, sample_id, perturbation, rate)` 决定：每次调用用 SHA-256 派生种子，建独立的 `random.Random`，不碰全局随机状态【读代码】。
- [x] 和处理顺序、全局随机状态无关：打乱样本顺序并且事先扰乱 `random` 和 `numpy` 的全局状态后，699 条结果完全相同【运行验证】。
- [x] 用它重新生成的 6291 条文本和提交的 `corrupted_validation_text.csv` 逐条相同；`sample_id`、原文、标签、条件、seed 列也全部一致【运行验证】。
- [x] 分母和取整符合协议：字符类的分母是非空白字符数，词删除的分母是按空白切分的词数，数量是 `round(n × rate)`。9 个条件 × 699 条逐条核对实际改动数量，0 条不符【运行验证】。
- [x] 字符替换后的字符一定和原字符不同，而且都来自 ASCII 字母和数字【运行验证】（只改大小写的情况见 C2）。
- [x] 空白：字符删除和字符替换都不选中空白，空白字符的序列在扰动前后相同【运行验证】（词删除见 C3）。
- [x] 标点：标点算在"非空白字符"里，会被删除或替换。这和协议、README 写的一致，不是 bug，只是确认一下它**没有**被保留。
- [x] 空文本、`None`、纯空白都会先变成 `[NO_TEXT]`【运行验证】（之后的处理见 B1）。
- [x] Validation 里没有任何一条在扰动后变成 `[NO_TEXT]`【运行验证】。
- [x] 提交的 CSV 用 pandas 默认方式读回来没有空值，也没有被当成 NaN 的文本（比如 "NA"、"null"）【运行验证】。

### `evaluate_robustness.py`

- [x] 从 `outputs/text/<run_id>/` 读 `config.json` 和 `best_model.pt`，`freeze_encoder`、`max_length`、`batch_size`、分词器 revision 都来自这个 run 的配置；`model.eval()` 和 `no_grad()` 都有【读代码】。
- [x] 只加载 Validation，没有碰 Test；没有训练或调参，不存在数据泄漏【读代码】。
- [x] 阈值来自配置，三个配置文件和参考 run 的配置都是 0.5【读代码】；提交的所有预测都满足 `predicted_label == (probability_1 >= 0.5)`【运行验证】。
- [x] 对齐：`shuffle=False`，`sample_id` 随 batch 带出，扰动前后做了顺序检查；提交的 9 个条件 × 2 个模型的 `sample_id` 顺序都和 metadata 一致【运行验证】。
- [x] 指标用共享的 `src/common/metrics.compute_metrics`。用提交的 error analysis 独立重算全部 20 行（2 个模型 × 10 个条件）的 8 个指标，和 summary CSV 的差在 1e-16 量级【运行验证】。
- [x] 下降量 = clean − 扰动后，正负号正确，重算一致【运行验证】。
- [x] clean 行和提交的参考预测一致（微调：标签全同，概率差 ≤ 4.5e-7；冻结 seed 42：完全相同）【运行验证】。
- [x] 各条件用的扰动文本和交给多模态组的那份 CSV 逐条相同【运行验证】（机制上的风险见 B6）。

### `train.py` 和 `evaluate.py` 的重构

- [x] 和旧代码逐行对比：除了 `train_generator`（已知问题 1），其余差别是参数化（`--config/--data_dir/--run_id/--seed/--overwrite`）、数据改用 `load_split`、种子和设备改用共享函数、多保存 `best_epoch` 等信息、排版变化。损失函数、优化器、训练循环、验证函数没有变【读代码】。
- [x] 最佳 checkpoint 按 Validation Macro-F1 选，严格大于才更新，所以并列时保留较早的 epoch【读代码】。
- [x] 类别权重只来自 Train（`train.py:250-289`；`evaluate.py` 用共享的 `class_weights_from_labels(train_df[...])`，只用于算验证 loss）【读代码】。
- [x] 不带 `--overwrite` 时，非空目录会报错【读代码】。
- [x] `--seed` 会覆盖配置里的 seed，并写进保存的 `config.json`；提交的三份冻结预测的 `seed` 列分别是 42、43、44，和 metrics JSON 一致【运行验证】。
- [x] `evaluate.py` 能读旧格式的配置（没有 `encoder_mode` 时会回退）【读代码】。
- [x] 训练和评估都没有读 Test【读代码】。
- [x] 四份提交的预测 CSV 通过 `scripts/verify_predictions.py`【运行验证】。

### `analyze_robustness_errors.py`

- [x] 四类判定逻辑正确。用提交的 CSV 独立重算 `change_type`，2 × 9 × 699 行全部一致【运行验证】。
- [x] 汇总计数和 `*_error_summary.csv` 全部一致，每个条件四类之和是 699【运行验证】。
- [x] `probability_change` = 扰动后 − clean，重算一致【运行验证】。
- [x] 合并用了 `validate="one_to_one"` 并检查行数是 699【读代码】。

### `summarize_frozen_runs.py` 和 `plot_robustness.py`

- [x] 三个 seed 的指标用提交的预测重算，和 metrics JSON 的差 < 5e-7（JSON 保留 6 位小数）【运行验证】。
- [x] 均值和标准差（ddof=1）和提交的汇总 CSV 一致【运行验证】。
- [x] 画图脚本读的列和 summary 对应，按比例排序后画线，clean 用水平虚线【读代码】。**PNG 图片本身我没有打开看。**

### README 的数字

- [x] 冻结 seed 42 和微调模型的鲁棒性表（各 10 行）、两张错误汇总表（各 9 行）、三 seed 表和均值 0.4834、参考指标表，都和提交的 CSV / JSON 四舍五入后一致【运行验证 + 人工核对】。

### 核验范围

- 已完成一次新版微调训练及 clean 评估；鲁棒性核验覆盖文本再生成和结果文件检查。完整扰动推理、冻结模型三个 seed 的重训不在此次核验范围内。
- 没有在其他 Python 版本上测试扰动是否一致。
- 没有检查 PNG 图片的内容。

---

## 4. 建议的单元测试（已知问题 3 的修改建议）

用 `unittest.TestCase`，不依赖数据集，都是纯字符串测试：

1. **确定性**：同样的参数调用两次，结果相同。
2. **不依赖全局状态**：中间调用 `random.seed(...)` 并消耗随机数，结果不变。
3. **不依赖顺序**：一批样本正序和乱序处理，每个 `sample_id` 的结果相同。
4. **随机键包含所需分量**：检查派生种子的键包含 `sample_id`、`perturbation`、`rate` 和 `seed`，用固定样例验证派生过程。不同键可能偶然产生相同扰动文本，尤其短文本可能都不变，不能断言每次换键输出必然不同。
5. **数量正确**：字符删除后非空白字符数减少恰好 `round(n × rate)`；字符替换后长度不变，恰好 `round(n × rate)` 个位置不同；词删除后词数减少恰好 `round(m × rate)`。把"五成双"的边界（n = 10、30、50 在 5% 下）写成显式用例，防止以后被改掉。
6. **替换字符**：每个被替换的位置新字符 ≠ 原字符，而且属于 ASCII 字母数字。
7. **空白保持**：字符删除和字符替换前后，空白字符的序列相同。
8. **短文本**：`"a"`、`"ab"` 在当前协议的 5%、10%、20% 三档条件下原样返回；不要把该断言扩大到任意比例。
9. **空输入**：`None`、`""`、`"   "` 的行为（等 B1 定下来以后，断言返回 `[NO_TEXT]`）。
10. **比例为 0 和 1**：对普通非空、非占位符输入，0 时原样返回；1 时字符删除和词删除返回 `[NO_TEXT]`。空输入和占位符按第 9 项另测。
11. **非法输入**：比例 < 0 或 > 1 报 `ValueError`；未知的扰动名报 `ValueError`。
12. **回归样例**：固定几条输入，把现在的输出写死成期望值（可以直接取提交 CSV 的前几行）。这一条最重要，它能在 Python 版本或实现变化导致文本改变时立刻报错，正好防住 B6 的风险。

---

## 5. 跨组备注

文字组与多模态组现有扰动协议不同，最终横向比较前需确认使用同一份扰动输入；两边还有同路径测试文件，整合时需留意冲突。

---

## 6. PR 评论草稿

精简稿见 [pr_comment_draft.md](pr_comment_draft.md)。
