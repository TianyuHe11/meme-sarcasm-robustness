# 本地分支与 main 整合准备

本周开发基于 `origin/multimodal_yi`，起点 `37e6602ecedc6d0f605686966b788abee97690c4`。
新工作树为 `D:\Meme_Project\multimodal-poster-20261125`，分支同名。
原来的 `meme-sarcasm-robustness` 和 `multimodal-visual-validation` 工作树保持原分支及文件。
共享 `.venv`、只读数据集和11月4日交接包，没有复制整套环境。

远端 main 起点为 `87d36bdb1e3650040a4221c6692b0cdcb2e1a6fd`。
main 与 yi 没有共同 Git 历史，所以**不要直接允许 unrelated histories 来合并全部旧文件**。
本次改动全部放在新的 `multimodal_week/` 和 `Team_Review/multimodal/matched_text_20261125/` 路径中，
便于把本周提交 cherry-pick 到 main 起点的独立本地分支。它不依赖 yi 的 `src` 模块，也不替换图片组代码。

本地整合检查使用 `multimodal-main-ready-20261125` 分支/同名工作树。最终状态与提交号由交付时的本地核验记录给出。
本轮不 push、不创建远端 PR、不合并远端 main、不合并文字组尚未关闭的 PR。
这只是本周模块的整合准备，不是宣称整个 yi 历史或所有旧训练代码已经统一进 main。

未来发布建议：从本地 main-ready 分支发 PR，附下方正文，并邀请另一位成员完成复查。
此时只需推送新增核心文件；完整数据集、模型权重、缓存、venv、原图案例目录无需推送。

## Suggested PR title

Add matched-input multimodal validation and poster-ready evidence

## Suggested PR body

Previous multimodal text-corruption results used different generated strings from the text team, preventing a matched comparison. This change evaluates the unchanged fusion and text-MLP heads on the text team's exact 6,291 corrupted validation strings and preserves per-prediction provenance. A standalone package allows integration without merging unrelated branch histories or changing existing image/text implementations.

The evidence includes 60 new prediction sets, a 130-set prediction audit, 62 paired conditional bootstrap comparisons, effective-noise counts, five scientific/architecture figures, and six descriptive cases. Clean labels reproduce exactly. Fusion is more resilient than the frozen text-MLP control to character corruption, but has no clear clean gain over the image MLP; blur comparisons do not establish an advantage over text. Prediction flips prevent the stronger claim that fusion ignores text.

Validation: integrity regression tests; complete offline CPU inference; clean feature/prediction parity; independent sklearn metric checks; exact saved-input, checkpoint and decompressed-CSV hashes; main-based integration and analysis reproduction. No retraining, threshold changes, dataset edits or Test evaluation. Named human case confirmation and another member's independent reproduction remain pending.

## Completed local verification

See `INTEGRATION_CHECK.json`: conflict-free cherry-pick onto main, 10 regression tests, byte-identical reanalysis of all three statistics tables, and a passing 8-sample model smoke run. The main-ready branch also adds a root README entry. No remote branch was changed.
