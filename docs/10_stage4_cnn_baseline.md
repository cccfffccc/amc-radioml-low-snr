# Stage 4 CNN Baseline / CNN 基线模型

## English Summary

Stage 4 trains a CNN baseline directly on raw RadioML I/Q sequences. This is the
first deep learning model in the project and provides the main reference point
for later low-SNR robustness improvements.

## 1. 本阶段目标

Stage 4 的核心问题是：

```text
CNN 直接从原始 I/Q 序列中学习特征，是否能明显超过传统手工特征 baseline？
```

Stage 3.5 中最好的传统 baseline 是：

```text
KNN k=15 subset, overall accuracy = 37.50%
```

CNN baseline 要和这个结果比较。

## 2. 模型输入

RadioML processed dataset 中：

```text
x shape = (220000, 2, 128)
```

单个样本：

```text
shape = (2, 128)
```

其中：

- channel 0: I component
- channel 1: Q component
- length 128: I/Q time sequence length

## 3. CNN 结构

当前 baseline 使用 1D CNN：

```text
Conv1d(2 -> 64)
BatchNorm
ReLU
MaxPool
Conv1d(64 -> 128)
BatchNorm
ReLU
MaxPool
Conv1d(128 -> 128)
BatchNorm
ReLU
AdaptiveAvgPool
Dropout
Linear(128 -> 11)
```

这是一个轻量 baseline，不追求复杂结构，目标是先建立可复现深度学习对照。

## 4. Quick Baseline 设置

由于当前环境是 CPU 版 PyTorch，训练速度有限，因此先使用 quick baseline：

```text
balanced train subset by (class, SNR)
full test set evaluation
```

默认参数：

```text
epochs = 3
batch_size = 256
max_train_per_group = 200
optimizer = Adam
learning_rate = 1e-3
```

## 5. 运行方式

```powershell
cd D:\CodexProjects\amc-radioml-project
python scripts\14_train_cnn_baseline.py --epochs 3 --max-train-per-group 200
```

如果想先快速测试：

```powershell
python scripts\14_train_cnn_baseline.py --epochs 1 --max-train-per-group 80 --run-name cnn_baseline_smoke
```

## 6. 输出文件

训练完成后会生成：

- `models/cnn_baseline_quick.pt`
- `experiments/cnn_baseline_quick_history.csv`
- `experiments/cnn_baseline_quick_metrics.json`
- `reports/figures/cnn_baseline_quick_training_history.png`
- `reports/figures/cnn_baseline_quick_accuracy_by_snr.png`
- `reports/figures/cnn_baseline_quick_confusion_matrix.png`

## 7. 评价方式

本阶段继续报告：

- validation accuracy
- test overall accuracy
- test accuracy by SNR
- normalized confusion matrix

重点不是只看 overall accuracy，而是看：

```text
CNN 在低 SNR 下是否仍然困难？
CNN 是否比 traditional baseline 更好地区分复杂调制类别？
```

## 8. Quick Baseline 结果 / Quick Baseline Results

当前已完成 CPU quick baseline：

```text
run_name = cnn_baseline_quick
device = cpu
epochs = 3
train subset size = 44000
validation subset size = 12000
test size = 33000
```

训练结果：

| Epoch | Train Acc | Val Acc |
|---:|---:|---:|
| 1 | 0.3925 | 0.1769 |
| 2 | 0.4927 | 0.3235 |
| 3 | 0.5098 | 0.4892 |

测试结果：

```text
Best validation accuracy: 0.4892
Test accuracy: 0.4936
```

和 traditional baseline 对比：

| Method | Test Accuracy |
|---|---:|
| Best traditional baseline: KNN k=15 subset | 0.3750 |
| CNN baseline quick | 0.4936 |

CNN quick baseline 已经明显超过传统手工特征 baseline。

## 9. Accuracy by SNR

部分 SNR 测试准确率：

| SNR (dB) | Accuracy |
|---:|---:|
| -20 | 0.0945 |
| -10 | 0.2945 |
| 0 | 0.6309 |
| 6 | 0.7248 |
| 12 | 0.7261 |
| 18 | 0.7333 |

可以看到：

```text
低 SNR 下 CNN 仍然接近随机猜测；
随着 SNR 增大，CNN 准确率明显提升；
高 SNR 下 quick CNN baseline 达到约 73%。
```

这说明后续“低 SNR 鲁棒性改进”有明确空间。

## 10. 阶段结论 / Stage Conclusion

当前 CNN baseline 还不是最终最优模型，因为：

- 只训练了 3 个 epoch
- 使用的是 CPU quick subset
- 模型结构较轻量

但它已经证明：

```text
直接从原始 I/Q 序列学习特征，比 9 个手工统计特征更有效。
```

### English Summary

The quick CNN baseline was trained on a balanced subset of 44,000 RadioML
examples for 3 epochs using CPU. It achieved 49.36% test accuracy, outperforming
the best traditional baseline of 37.50%. The accuracy-by-SNR curve shows that
performance remains close to random guessing at very low SNR, but increases to
around 73% at high SNR. This establishes a meaningful CNN reference point and
motivates later low-SNR robustness improvements.

## 11. Stronger CNN Baseline

在 quick baseline 之后，又训练了一个更强的 CPU baseline：

```text
run_name = cnn_baseline_stronger
device = cpu
epochs = 8
train subset size = 66000
validation subset size = 16000
test size = 33000
```

结果：

```text
Best validation accuracy: 0.5133
Test accuracy: 0.5169
```

和 quick baseline 对比：

| Run | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN baseline quick | 0.4936 | 0.2145 | 0.5876 | 0.7256 |
| CNN baseline stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |

解释：

```text
更强 baseline 提高了 overall accuracy，尤其提升了中高 SNR 表现；
但极低 SNR 表现没有提升，反而下降。
```

这说明：

```text
提高整体模型训练强度不一定自动提升低 SNR 鲁棒性。
```

后续低 SNR 改进应该明确以低 SNR 或分段 SNR 指标为优化目标，而不是只追求 overall accuracy。
