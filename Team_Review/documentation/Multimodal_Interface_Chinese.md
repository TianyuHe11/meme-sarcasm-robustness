> GitHub 整合说明：仓库已有共享决策 D13 和多模态实现，使用文本首 token、分别 L2 归一化与 [text,image] 拼接。下文保留原交接说明；当前实现见 [英文接口说明](../../docs/Multimodal_Interface_English.md)。

# 图片与多模态接口确认

状态：图片端实现已核对；尚未取得多模态组回复。

## 已核对的图片端接口

| 项目 | 当前实现 |
|---|---|
| 模型 | `openai/clip-vit-base-patch32` |
| revision | `3d74acf` |
| 模型状态 | 冻结全部参数，`eval()`，关闭梯度 |
| 图片读取 | 共用 `load_image()`，转 RGB；GIF 取初始帧；允许截断图片 |
| 预处理 | 同 revision 的官方 `CLIPProcessor`，不加额外增强 |
| 特征 | `vision_model(...).pooler_output`，内部 post-LayerNorm 后、投影前 |
| 维度与类型 | `[N,768]`，CPU `torch.float32` |
| 额外归一化 | 图片 baseline 没有再做 L2 归一化 |
| 缓存字段 | `sample_id`、`features`、`labels` |
| 对齐规则 | 按 `sample_id` 连接，检查唯一性、完整性及标签一致性 |

多模态模型可以复用冻结编码器的特征，不需要复用图片分类器的 768→2 分类层。

## 待多模态组确认

1. 确定接收上述 768 维特征、相同 revision 和预处理。
2. 文字模型使用项目规定的 DistilBERT revision；确认用首 token 表示还是排除 padding 的平均池化，得到每段文本一个 768 维向量。
3. 建议融合时对两种向量分别执行 `torch.nn.functional.normalize(x, p=2, dim=-1, eps=1e-12)`，再按 `[text, image]` 拼成 `[N,1536]`。这是待确认方案，尚未加入图片 baseline。
4. 内部 LayerNorm 与额外 L2 归一化是两种不同操作。
5. 若改用数据均值/方差标准化，只能在 Train 拟合统计量，再用于 Validation/Test。
6. 必须按 `sample_id` 对齐，保持固定 split 和完整样本集合。

两个向量不需要维度相同才能拼接；维度相同也不表示它们已经处于同一语义空间。

## 可直接发给组员的消息

图片端接口确认一下：我们使用 `openai/clip-vit-base-patch32@3d74acf`，官方 processor，冻结编码器，取 `vision_model(...).pooler_output`，每张图 768 维 float32，不经过 512 维投影层。缓存带 `sample_id` 和标签。图片 baseline 没有额外做 L2 归一化。多模态端是否确定对文字/图片分别做 L2 normalize，再按 `[text, image]` 拼成 1536 维？另外请确认 DistilBERT 文字向量采用首 token 还是 masked mean pooling。我们按 `sample_id` 对齐。请回复这些接口，方便固定配置和复现实验。
