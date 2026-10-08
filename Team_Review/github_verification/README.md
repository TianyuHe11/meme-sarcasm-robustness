# GitHub integration verification / GitHub 整合验证

本次在合并后的代码上重新运行 15 项回归测试，并复评完整的 699 个 Validation 样本；预测与概率 CSV 逐字节一致。多模态代码、D13 和 Mac 复现记录保留。数据集、缓存及完整编码器未纳入整合文件。

The merged code passed 15 regression tests and replayed all 699 Validation samples with a byte-identical prediction/probability CSV. Multimodal source, decision D13 and the Mac reproduction record are retained. The integration excludes the dataset, feature tensors and full encoders.

- [Check results](checks.json)
- [Regression log](regression_tests.log)
- [Checkpoint replay log](checkpoint_replay.log)

The earlier complete 11-step run is recorded in [the original code-fix report](../code_fixes/Code_Fixes_Verification.md). Test was not scored in this verification.
