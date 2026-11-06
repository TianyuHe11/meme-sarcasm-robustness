# AI 辅助的独立交叉核验汇总（7 个子代理，2026-11-05）

**做法**：full 完成后，用 Claude Code 启动 7 个相互独立的子代理，每个负责一个角度。

- 它们只拿到原始文件路径（交接包、共享数据、新 full 输出、日志），并被明确禁止读取我自己的比对结果（`checks/`、`tools/`、`draft/`），以免被我的结论带偏。
- 每个子代理在 `repro_20261105/verification/<角度>/` 下自己写脚本，从原始文件重算，按固定 schema 返回结论、证据和发现的问题。这些脚本和输出放在本地证据 ZIP 中。
- 这是 **机器核验**，不代替组员的人工语义审核。

**总体结论**：**没有任何 blocking 级别的问题**。5 个角度判定 `consistent`。
另外 2 个判定为 `discrepancy_found`，但指出的都是交接 **文档本身** 的小问题，或预期中的 float32 末位差异，不是复现差异；详见下表。
所有问题都是 `informational` 或 `minor`。

| 角度 | 结论 | 关键证据（子代理自己重算） |
|---|---|---|
| ids_order_labels | consistent | 新旧两边各 138 个预测文件（114 组 + 24 个扩展文件，共 96,462 行），以及 8 个图像缓存、11 个文本缓存、11 个 jsonl、`sample_manifest`、`donor_map`（是一个 699 长的单循环置换，无自身替换），ID/顺序/标签与数据集逐条一致。共核对 915 个文件，0 失败。 |
| threshold_0p5 | consistent | 新旧各 79,686 行，`pred == (p >= 0.5)` 0 违反，0 行恰好等于 0.5。<br>每组能复现全部标签的阈值区间都包含 0.5（114/114），所有组的交集是 (0.4999932, 0.5000029]：阈值向上偏离超过约 2.9e-6、或向下偏离超过约 6.8e-6，就会改变某些标签。<br>代码中 0.5 是字面量，管线中没有阈值搜索；9 个 checkpoint 的阈值都是 0.5。<br>子代理用 float64 自写的分类头重算 159,372 行，0 标签差异。 |
| class0 | consistent | 自写混淆计数，114 组的 TN/FP/FN/TP 与新旧 `metrics.csv` 0 差异，指标差 ≤ 1.1e-16。<br>gray 下融合三个 seed 的 TN 为 0/0/1，预测为 0 的条数为 3/2/10，与 `audit.json` 一致；图片 MLP 全部预测为 1。<br>“灰图非讽刺类接近失效”成立，且原文的说法偏保守。 |
| metrics_and_headlines | discrepancy_found（仅文档） | 114 组指标、8 个指标 × 114 行的 drop、1,216 个均值/SD 单元，用精确有理数重算，误差 ≤ 8.5e-17。<br>自写的 bootstrap 区间与 CSV 的差 ≤ 1.7e-18。<br>SUMMARY 中 11/11 个数字复现；文本文档的主结果表 33/33 复现，bootstrap 表 11/12 复现（不符的是 −0.0097，见下）。<br>发现 2 处文档数字问题和 1 处措辞问题，见下。 |
| probabilities_and_text | discrepancy_found（预期的浮点差） | 0 处标签分歧，47,209/79,686 行概率完全相等，最大 \|Δp\| 1.19e-6。<br>jsonl 11/11 逐字节相同；用三种方式重新生成全部 11 个条件的派生文本，0 差异。<br>文本特征 0/11 个 bitwise 相等，最大 5.25e-6。<br>在本机重跑能逐位复现新结果：分类头在 1/4/8/16 线程下都逐位一致，编码器在 4 线程下逐位复现新特征。差异来自跨机器的 CPU 内核路径。 |
| integrity_and_logs | consistent | 交接目录：723/723 个文件与 ZIP 成员逐字节相同，SHA256SUMS 722/722，MANIFEST 721/721，没有多余文件；目录 mtime 证明运行期间没有新建或删除文件。<br>数据目录：6,995/6,995 个文件与数据 ZIP 一致，tree 与 BEFORE 逐字节相同。<br>四次运行都是 exit 0；日志中的 177 行指标与输出文件一致。<br>Test：扫描了 23 个可达文件，所有加载器的参数都是 `'validation'`。 |
| freshness_independence | consistent | 子代理自写前向计算（不 import 仓库代码）：与新结果逐位相同 79,686/79,686 行，与参考只有 47,209 行相同，说明新结果确实是在本环境中计算的，而不是复制或加噪。<br>下游的图片 MLP 与文本步骤引用的是 **新** visual manifest（`5412e61d…`），不是参考的（`c91135f1…`）。<br>409 个新输出文件的 mtime 都在 full 运行窗口内；本机找不到参考环境的痕迹（`D:\Meme_Project`、Python 3.12.1）。 |

## 子代理发现的问题及处理

| 问题 | 严重度 | 处理 |
|---|---|---|
| float32 概率末位、新文本特征、概率派生诊断量与参考不完全相同 | informational | 预期中的跨平台效应，记录在 README §7，不强行对齐 |
| 视觉侧 48 组只重跑分类头，没有重新做图像扰动和 CLIP 编码 | minor | 交接设计如此，README §0 已写明范围 |
| 文档 `multimodal_visual_mlp_control.md:55` 写 0.2215，数据是 0.2202 | informational | 我已复核，记录在 README §8-9 |
| 文档 `multimodal_text_robustness.md:80` 写 −0.0097，应为 −0.0096 | informational | 我已复核，记录在 README §8-13 |
| 文档引用依赖具体机器的数值（8.11e-6；2.12e-6/2.92e-6/1.73e-6） | informational | README §8-13 |
| SUMMARY 中“部分遮挡下融合均值较高”的措辞（occlusion_40 下融合反而较低） | informational | README §8-13 |
| occlusion_10 drop 优势区间的下界对 bootstrap seed 敏感（15/20 排除 0） | informational | 我用 seed 0–19 复核，同样是 15/20（agent 用的是 seed 1–20）；记录在 README §8-14，脚本 `tools/supplementary_checks.py` |
| validation 与 train 有 2 对图片和文本完全相同的样本，其中 1 对标签矛盾 | minor（数据集属性） | 我已复核，记录在 README §8-10，**未修改数据** |
| 没有 ZIP 外部 `.sha256` | minor | **已解决**：GitHub `multimodal_yi` 分支（`dc06cd0`）的 `handoff_release.json` 记录的 `archive_sha256` 和 `archive_bytes` 与本次计算一致（README §8-1，日志 18） |
| Git Bash `unzip` 会导致 verify 失败（日志 16，属于有意做的额外测试） | minor | README §8-2 |
| `SHA256SUMS.txt` 是 CRLF；`MANIFEST.json` 不在自身清单中，所以 verify 报 721 个文件 | informational | README §8-3 |
| visual manifest 中的反斜杠路径、`review_cases.csv` 中的绝对路径 | informational | README §8-4，以及 §7 |
| `repository_commit`：参考记的是上游基线 `1211a63…`，新 run 是 null | informational / minor | README §8-5 |
| visual manifest 没有顶层 `threshold` | informational | README §8-12 |
| checkpoint 是在同一份 validation 上选出的 best epoch（模型选择带来的乐观偏差） | informational | README §8-11，交给统计审核 |
| 日志缺口：解压步骤没有日志；verify 运行时依赖安装还没结束 | informational | README §3 流程说明。最终完整性复查补在单元测试与补充检查之后（日志 18） |
| `flip_rate` 等诊断量以 float32 保存，例如 0.37195995 对应精确值 260/699 | informational | 不影响翻转计数，未单列 |
| 历史 `…_reproduction_cpu` 预测与发布的 seed42 预测有 79 个标签不同（那是不同权重的 CPU 重训） | informational | 不在本管线中，不影响复现 |
