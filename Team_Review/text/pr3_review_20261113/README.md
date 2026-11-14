# PR #3 第二成员审阅与核验材料

整理日期：2026-11-13。复核者：Anxiao Pang（Pax-pi），Agent 协助执行与整理。

审阅对象为文字组 PR #3 的固定提交 `3a49aa86b21df06dbfb69a9418806a55d242e044`（短写 `3a49aa8`）。本包保存实验记录，并提供预测指标与扰动文本的核验入口；评估数据为 Validation。

## 一条命令核验

从仓库根目录执行，将示例数据路径换成自己的解压目录：

```bash
/usr/local/bin/python3 scripts/verify_text_pr3_review.py --data-dir /path/to/MMSoc_Memotion_exported
```

入口只需 Python 标准库和 Git，不加载模型，不需要 torch、MPS 或原训练环境。`/usr/local/bin/python3` 是本机 Python；其他机器可换为自己的 Python 3。数据根目录应包含 `validation/metadata.csv`。数据不随本包提交。

核验入口从本地 Git 对象读取上述固定提交的扰动代码和提交文件。若本地没有该提交，脚本会报错；需先取得包含该提交的仓库历史。具体检查包括五份已保存预测的指标和对齐、6,291 条扰动文本的再生成、随机性独立性、未变化数量，以及三条主要审阅意见的文件或代码依据。没有重跑完整鲁棒性指标核算或模型推理。

命令默认将 JSON 输出到终端。保存新的核验记录时添加 `--output`：

```bash
/usr/local/bin/python3 scripts/verify_text_pr3_review.py --data-dir /path/to/MMSoc_Memotion_exported --output /tmp/text_pr3_verification_new.json
```

输出路径必须不存在，脚本拒绝覆盖已有证据。已归档的本轮检查结果见 [verification_20261113.json](verification_20261113.json)，其中记录输入文件 SHA-256、审阅提交、检查时 Python 版本和验证范围。时间与机器环境不同会使新 JSON 与归档文件不同，应比较检查结论及输入 hash，而非要求整个 JSON 逐字相同。

`PASS` 表示样本对齐、保存指标及文本生成检查通过。扰动检查使用固定提交的实现重新生成文本，不是独立重新实现算法；其他 Python 版本若出现差异，应先核对版本和协议。

## 核验入口的验收

```bash
/usr/local/bin/python3 -m unittest discover -s tests -p test_text_pr3_review_verifier.py -v
```

本轮 8 项验收通过，执行输出见 [acceptance_tests_20261113.txt](acceptance_tests_20261113.txt)：原始材料通过；重复 ID、错误真实标签、NaN 概率、被修改的扰动文本会被拒绝；已有输出保持原样；缺失数据目录或固定 Git 对象会明确失败。损坏数据在临时副本中构造；缺失 Git 对象用模拟方式检查。测试同样不训练或推理模型。

## 材料在哪里

| 文件或目录 | 用途 |
|---|---|
| [review_report.md](review_report.md) | 中文完整报告；区分本轮核验、历史 Agent 记录、推测和未执行项 |
| [pr_comment_draft.md](pr_comment_draft.md) | 复核者认可的三条主要意见及复现结论 |
| [reproduction/predictions_validation.csv](reproduction/predictions_validation.csv) | 新版微调重训的 699 条逐样本预测，可独立重算混淆矩阵和指标 |
| [reproduction/metrics_validation.json](reproduction/metrics_validation.json)、[config.json](reproduction/config.json) | 新版重训的指标与设置 |
| [reproduction/training_log.csv](reproduction/training_log.csv)、[training_info.json](reproduction/training_info.json) | 各轮结果、最佳轮和训练耗时 |
| [reproduction/repro.log](reproduction/repro.log) | 原始执行日志，按原字节保留，包括一次失败及后续成功步骤 |
| [reproduction/confusion_matrix_validation.png](reproduction/confusion_matrix_validation.png) | 历史评估生成的混淆矩阵图片；未在本轮进行图片视觉检查 |
| [reproduction/comparison.txt](reproduction/comparison.txt) | 历史三组结果的对比摘要，不代替逐样本预测或本轮 JSON |

五份 clean 预测中，队友旧微调参考在 [父目录](../predictions_validation.csv)，三次旧代码本地重训分别在 [原环境第一次](../reproduction_20261021/predictions_validation.csv)、[同环境重复](../repeat_same_environment_20261021/predictions_validation.csv)、[锁版本环境](../locked_environment_20261021/predictions_validation.csv)。这些已有材料不重复拷贝，故本包应连同仓库使用，不能只拷出本文件夹后执行全部检查。

## 11 月 12 日的历史重训

运行使用已有的 `csci566-text-lock` Conda 环境、Python 3.12.4、torch 2.11.0、torchvision 0.26.0、transformers 5.18.0，训练设备为 MPS。主要版本来自原始日志；当次运行未保存完整依赖快照。此前锁版本环境的安装记录见 [conda_lock_environment.md](../conda_lock_environment.md)。

设置为完整微调（`freeze_encoder=false`）、seed 42、batch 16、最大长度 128、学习率 `1e-5`、3 epochs、weight decay 0.01、阈值 0.5，固定模型 revision 见保存的 config。以下是当时训练、评估和预测校验命令，需在上述提交对应的独立代码目录、已配置训练依赖和模型缓存的条件下运行；它们不是本包的轻量核验入口：

```bash
export MEMOTION_DATA_DIR=/path/to/MMSoc_Memotion_exported
python -m src.text.train --config configs/text_finetuned.json --run_id distilbert_finetuned_reproduction_seed42 --seed 42
python -m src.text.evaluate --run_id distilbert_finetuned_reproduction_seed42
python -m scripts.verify_predictions outputs/text/distilbert_finetuned_reproduction_seed42/predictions_validation.csv --data_dir "$MEMOTION_DATA_DIR"
```

原始日志显示，训练、clean 评估、预测校验均退出 0，使用 MPS，最佳 checkpoint 来自 epoch 3，训练循环约 262 秒。Macro-F1 为 0.478606，参考为 0.482030，绝对差约 0.003424，满足 D11 的 0.01 容差；118/699 条分类不同。四次本地微调均为 seed 42，不是独立三 seed 实验，也没有复现冻结基线三次训练。

同一日志中更早的 `python src/verify_dataset.py` 因硬编码的相对数据路径报 `FileNotFoundError`、退出 1。外层脚本遇错后继续执行了训练和评估。再次核验请使用上方标准库入口；历史驱动依赖的临时目录已不存在。

**该次新版重训的 `best_model.pt` 未保留。** 本包能核对保存的预测、指标和历史日志，不能重新加载该次 checkpoint，也不能从这些文件重建模型权重。核验代码取自固定 Git 提交；历史日志未记录运行时源码 hash，历史代码来源依据审阅及 worktree 记录。

## 交接备注

文字组与多模态组现有扰动协议不同，最终横向比较前需确认使用同一份扰动输入；两边还有同路径测试文件，整合时需留意冲突。
