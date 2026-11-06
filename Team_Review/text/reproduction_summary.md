# 文字基线复现总结 / Text baseline reproduction summary

日期：2026-10-21。参考提交：`f59b093`。执行说明：本地运行、检查和报告整理由 Agent 协助完成；人工案例复核尚未完成。

后续进展（2026-11-05）：32 例人工案例复核已由第二成员完成，详见 [manual_review_second_member.md](manual_review_second_member.md)。下文按 10/21 当时状态保留。

已在 Mac 的 MPS 设备上完成三次原配置的完整训练和 checkpoint 重载评估。三次 Validation Macro-F1 均与文字组参考结果接近，满足共同决策 D11 的绝对差不超过 0.01 的复现标准。原始训练代码、实验配置和队友结果未修改，三次新运行分别保留。

| 运行 | Validation Macro-F1 | Accuracy | Class 0 F1 |
|---|---:|---:|---:|
| 文字组参考 | 0.482030 | 0.586552 | 0.249351 |
| 本地原环境第一次 | 0.482415 | 0.615165 | 0.220290 |
| 本地原环境第二次 | 0.483330 | 0.616595 | 0.220930 |
| 本地锁版本 Conda 环境 | 0.482415 | 0.615165 | 0.220290 |

所有本地运行均使用固定版本 DistilBERT、完整微调、seed 42、batch 16、最大长度 128、学习率 `1e-5`、3 epochs、阈值 0.5；最佳 checkpoint 均来自第 3 轮。每次训练循环约 4–5 分钟。三次使用同一 seed，不构成多 seed 改进实验。

**已核验的内容：**数据划分数量为 Train 5,593、Validation 699、Test 700；字段、标签映射、ID 和实际缺失文字处理符合预期。类别权重仅从 Train 计算，训练使用加权交叉熵，按 Validation Macro-F1 保存最佳模型。每次重载后均生成 699 条有效预测，独立重算指标与保存值、最佳轮日志一致。原有 32 条案例与数据和预测的字段对应关系也已核对。

**关于重复运行与环境差异：**

- 同一原环境两次运行只有 1 / 699 条分类变化：该样本概率从 0.49861 变为 0.50403，跨过 0.5 阈值。说明当前设置并非逐位确定，但这两次的分类变化很小。
- 新 Conda 环境的 macOS 适用 53 项依赖全部符合 `requirements-lock.txt`。新旧环境处理完整 Train / Validation 后的 token IDs、attention mask、标签和样本顺序完全一致。
- 锁环境与原环境第一次的 699 条分类全部相同，概率有小差异；与队友参考仍有 66 条分类不同。因此本次对照不支持将依赖版本差异作为主要解释，也不能据此认定原因就是 MPS。进一步定位仍需队友实际环境、设备及数据/checkpoint 记录。

**模型问题仍然存在：**三次本地运行均呈现 Train loss 下降、Validation loss 上升，Macro-F1 在第 2 轮下降后于第 3 轮回升。Class 0 F1 仅约 0.220，低于参考的 0.249；总体分数接近不代表少数类问题已解决，也不能把这次复现当作模型改进。

**当前验收状态：**Reviewer checklist 11 项中，10 项已有执行或代码核对证据，剩余选定正确/错误案例的实质审阅。后续重点是案例解释、class 0 错误原因以及完整代码审查；本次没有做调参、多 seed、完整 CPU 重训或 Test 最终评分。Test 元数据只用于完整性检查。

结论：训练与评估流程在本地可以完整复现，并达到团队的 Macro-F1 容差标准；当前具备可审阅的复现证据，仍需人工案例复核和最终审阅后再决定合并。

详细证据：

- [首次复现报告](reproduction_report.md)
- [同环境重复运行](same_environment_repeat_report.md)
- [锁环境训练对照](locked_environment_report.md)
- [锁环境安装与验证](conda_lock_environment.md)
- [原交付文件一致性检查](second_member_review.md)
- [32 例人工案例复核（2026-11-05）](manual_review_second_member.md)
