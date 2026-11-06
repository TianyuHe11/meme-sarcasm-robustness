# Text Baseline Team Review / 文本基线小组审查

## 当前文本模型 / Current text model

文本基线使用 DistilBERT Base Uncased 对梗图中的 `text_input` 字段进行二分类，预测是否包含讽刺。

The text baseline uses DistilBERT Base Uncased to classify the meme `text_input` field as sarcastic or non-sarcastic.

```text
text_input
 -> DistilBERT tokenizer
 -> DistilBERT encoder
 -> first-token 768-d representation
 -> dropout
 -> linear classifier 768 -> 2
 -> sarcasm probability and label
```

标签 / Labels:

- `0` = not sarcastic / 无讽刺
- `1` = sarcastic / 有讽刺

Decision threshold: `0.5`

Primary validation metric: Macro-F1

---

## 当前状态 / Current status

| 项目 / Item | 状态 / Status |
|---|---|
| 共享数据完整性 / Shared dataset integrity | 已检查 / Checked |
| 文本数据加载 / Text data loading | 已完成 / Complete |
| DistilBERT tokenizer / DistilBERT 分词 | 已完成 / Complete |
| 冻结编码器基线 / Frozen-encoder baseline | 已完成 / Complete |
| DistilBERT full fine-tuning | 已完成 / Complete |
| Weighted cross-entropy | 已完成 / Complete |
| Validation evaluation | 已完成 / Complete |
| Prediction CSV | 已生成 / Generated |
| Confusion matrix | 已生成 / Generated |
| Manual review | 第二成员已复核，见 [manual_review_second_member.md](text/manual_review_second_member.md) / Reviewed by second member |
| Independent reproduction by second member | 已完成，见 [reproduction_summary.md](text/reproduction_summary.md) / Complete |
| Test-set scoring | 未运行，保留最终评估 / Not run; reserved for final evaluation |

---

## 数据集检查 / Dataset verification

The shared dataset was checked against the project contract.

| Split | Samples |
|---|---:|
| Train | 5,593 |
| Validation | 699 |
| Test | 700 |
| Total | 6,992 |

Training class counts:

| Label | Meaning | Count |
|---:|---|---:|
| 0 | Not sarcastic | 1,226 |
| 1 | Sarcastic | 4,367 |

The following checks passed:

- Required fields `sample_id`, `text_input`, and `sarcasm_binary` are present.
- No duplicate `sample_id` values within a split.
- No `sample_id` overlap across Train, Validation, and Test.
- Binary sarcasm mapping matches the project contract.
- Missing `text_input` values are converted to `[NO_TEXT]` by the dataset loader.
- Validation contains exactly 699 samples.

---

## 固定接口 / Fixed interfaces

| Item | Value |
|---|---|
| Text model | `distilbert/distilbert-base-uncased` |
| Text revision | `1c4513b2eedbda136f57676a34eea67aba266e5c` |
| Input field | `text_input` |
| Target | `sarcasm_binary` |
| Sample key | `sample_id` |
| Maximum sequence length | 128 |
| Text representation | First token of `last_hidden_state`, 768-d |
| Seed | 42 |
| Decision threshold | 0.5 |
| Primary metric | Validation Macro-F1 |
| Loss | Weighted Cross-Entropy |

Class weights are calculated from the Train split only.

For the current dataset:

```text
class 0 weight ≈ 2.2810
class 1 weight ≈ 0.6404
```

---

## Validation 实验 / Validation experiments

All results below use the fixed 699-sample Validation split and seed 42.

| Run | Encoder | Learning rate | Epochs | Macro-F1 | Accuracy | F1 class 0 | F1 class 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen DistilBERT baseline | Frozen | 1e-3 | 5 | 0.4658 | 0.5236 | 0.2900 | 0.6416 |
| Fine-tuned DistilBERT | Trainable | 2e-5 | 5 | 0.4786 | 0.6295 | 0.1981 | 0.7591 |
| Current best fine-tuned run | Trainable | 1e-5 | 3 | **0.4820** | 0.5866 | 0.2494 | 0.7147 |

The current model is selected using Validation Macro-F1.

The current best run uses:

```text
batch_size = 16
learning_rate = 1e-5
epochs = 3
seed = 42
threshold = 0.5
freeze_encoder = false
```

---

## 当前最佳结果 / Current best result

Current best validation metrics:

```text
Macro-F1:   0.4820
Accuracy:   0.5866

Class 0:
Precision:  0.2143
Recall:     0.2981
F1:         0.2494

Class 1:
Precision:  0.7621
Recall:     0.6729
F1:         0.7147
```

The model performs substantially better on sarcastic examples than on non-sarcastic examples.

This class-specific difference should be considered when comparing the text baseline with the image and multimodal baselines.

---

## 审查文件 / Files for review

Text implementation:

```text
src/dataset.py
src/model.py
src/train.py
src/evaluate.py
src/verify_dataset.py
```

Configuration:

```text
configs/text_baseline.json
```

Current review artifacts:

```text
Team_Review/text/config.json
Team_Review/text/metrics_validation.json
Team_Review/text/predictions_validation.csv
Team_Review/text/confusion_matrix_validation.png
Team_Review/text/training_log.csv
Team_Review/text/manual_review.csv
```

---

## 训练 / Training

Run from the repository root.

The dataset is currently expected at:

```text
data/MMSoc_Memotion_exported/
```

with:

```text
train/metadata.csv
validation/metadata.csv
test/metadata.csv
```

Run dataset verification:

```bash
python src/verify_dataset.py
```

Train the text model:

```bash
python src/train.py
```

The training script:

- sets seed 42
- calculates class weights from Train only
- uses weighted cross-entropy
- evaluates on Validation after each epoch
- selects the best checkpoint by Validation Macro-F1
- records training history and training duration

---

## 评估 / Evaluation

After training:

```bash
python src/evaluate.py
```

Evaluation produces:

```text
metrics_validation.json
predictions_validation.csv
confusion_matrix_validation.png
```

The prediction CSV contains:

```text
sample_id
true_label
predicted_label
probability_1
model_name
split
seed
```

The current validation file contains exactly 699 prediction rows.

---

## 已知问题 / Known issues

### Class imbalance

The training set contains substantially more sarcastic samples than non-sarcastic samples:

```text
class 0: 1,226
class 1: 4,367
```

Weighted cross-entropy is used to reduce the effect of this imbalance.

### Class 0 performance

The largest current weakness is class 0 performance.

Current best run:

```text
F1 class 0 = 0.2494
F1 class 1 = 0.7147
```

The model therefore remains considerably better at recognizing sarcastic examples than non-sarcastic examples.

### Fine-tuning behavior

The `2e-5` five-epoch experiment showed signs of overfitting:

```text
training loss decreased strongly
while validation loss increased
```

Reducing the learning rate to `1e-5` and training for three epochs produced the current best Validation Macro-F1.

---

## 人工检查 / Manual review

Manual review should include selected correct and incorrect Validation predictions.

Recommended categories:

- correct class 0
- incorrect class 0
- correct class 1
- incorrect class 1
- high-confidence correct predictions
- high-confidence incorrect predictions

Manual review is intended to explain selected cases. It should not be used to modify dataset labels or estimate the overall error rate.

See:

```text
Team_Review/text/manual_review.csv
```

---

## 第二位成员复现 / Independent reproduction

The second Text Group member should reproduce one complete run.

Recommended steps:

```bash
python src/verify_dataset.py
python src/train.py
python src/evaluate.py
```

Reviewer should confirm:

- dataset verification succeeds
- Train contains 5,593 samples
- Validation contains 699 samples
- weighted cross-entropy is used
- best checkpoint is selected by Validation Macro-F1
- evaluation produces 699 prediction rows
- confusion matrix is generated
- class-wise metrics are reported

Exact floating-point results may vary slightly across hardware/software environments.

---

## Reviewer checklist / 审查清单

- [ ] Verify dataset fields and binary label mapping
- [ ] Verify missing text handling
- [ ] Verify pinned DistilBERT model and revision
- [ ] Verify class weights use Train only
- [ ] Verify weighted cross-entropy
- [ ] Verify best model selection uses Validation Macro-F1
- [ ] Verify Validation contains 699 predictions
- [ ] Review confusion matrix
- [ ] Review selected correct and incorrect examples
- [ ] Reproduce one complete training/evaluation run
- [ ] Record reproduction results
