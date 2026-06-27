# Stage 3.5 RadioML 传统 Baseline / RadioML Traditional Baseline

## English Summary

Stage 3.5 applies traditional machine learning baselines to the processed
RadioML 2016.10A dataset. This bridges the earlier synthetic-data experiments
and the later CNN baseline by showing how handcrafted features perform on a
larger and more realistic public dataset.

## 1. 本阶段目标

本阶段的核心问题是：

```text
Stage 2 中的手工特征和传统分类器，在 RadioML 2016.10A 上还能做到什么程度？
```

这一步不是最终模型，而是 CNN baseline 前的对照实验。

## 2. 为什么需要这一步

如果直接进入 CNN，我们无法判断：

- CNN 到底比传统方法强多少？
- 手工特征在真实公开数据集上是否仍然有效？
- RadioML 的难点主要来自低 SNR，还是来自调制类别本身？

因此，需要先建立 RadioML traditional baseline。

## 3. 实验设置

数据：

```text
data/processed/radioml2016_10a/radioml2016_10a_dataset.npz
```

固定划分：

```text
train: 154000
test:  33000
```

特征：

```text
Stage 2 中的 9 个 handcrafted statistical features
```

模型：

- Nearest Centroid
- Gaussian Naive Bayes
- KNN k=15 subset

说明：RadioML 训练集较大，KNN 如果使用全部训练样本作为近邻库会很慢。因此当前 KNN 使用按 `(class, SNR)` 分层抽样的 reference subset，作为可运行的传统 baseline。

## 4. 运行方式

```powershell
cd D:\CodexProjects\amc-radioml-project
$env:PYTHONPATH="D:\CodexProjects\amc-radioml-project\src"
python scripts\13_radioml_traditional_baselines.py
```

输出文件：

- `experiments/stage3_5_radioml_traditional_results.csv`
- `reports/figures/radioml_traditional_accuracy_by_snr.png`
- `reports/figures/radioml_traditional_confusion_matrix_*.png`

## 5. 重点观察

你需要重点看：

- overall accuracy 是否明显低于 synthetic dataset
- accuracy 是否随 SNR 增大而提升
- 哪些 modulation classes 容易混淆
- 传统特征是否足以处理 RadioML

## 6. English Summary for Report

In Stage 3.5, traditional machine learning baselines are evaluated on the
processed RadioML 2016.10A dataset using handcrafted statistical features.
Nearest-centroid, Gaussian Naive Bayes, and a subset-based KNN baseline are
compared using overall accuracy, accuracy-by-SNR curves, and confusion matrices.
This experiment provides a non-deep-learning reference point before training CNN
models on raw I/Q samples.

## 7. 当前实验结果 / Current Results

Overall accuracy:

| Model | Overall Accuracy |
|---|---:|
| Nearest Centroid | 0.2348 |
| Gaussian NB | 0.3224 |
| KNN k=15 subset | 0.3750 |

当前最佳传统 baseline：

```text
KNN k=15 subset, overall accuracy = 37.50%
```

结果文件：

- `experiments/stage3_5_radioml_traditional_results.csv`
- `reports/figures/radioml_traditional_accuracy_by_snr.png`
- `reports/figures/radioml_traditional_confusion_matrix_knn_k15_subset.png`

## 8. 结果分析 / Result Analysis

和 synthetic dataset 相比，传统 ML baseline 在 RadioML 上性能明显下降。

这说明：

```text
RadioML 2016.10A 比前面的合成数据复杂得多，简单全局统计特征不足以表达真实 I/Q 序列中的调制结构。
```

accuracy-by-SNR 曲线显示：

- 极低 SNR 下，三种模型都接近随机猜测。
- 随着 SNR 增大，模型准确率逐渐上升。
- KNN 在高 SNR 下能达到约 60% 左右，但仍明显不足。

KNN 的 normalized confusion matrix 显示，模型虽然在部分类别上有一定识别能力，但仍存在明显混淆，例如：

- QAM16 与 QAM64
- AM-DSB、AM-SSB、WBFM
- PSK 类调制之间

这些混淆说明手工统计特征难以完整捕捉 RadioML 中的时序结构、相位变化和更复杂的调制特征。

## 9. 阶段结论 / Stage Conclusion

Stage 3.5 建立了 RadioML 上的传统 ML 对照组。

关键结论：

```text
传统手工特征在 RadioML 2016.10A 上只能提供有限性能，最佳传统 baseline 为 KNN k=15 subset，整体准确率 37.50%。这为后续 CNN baseline 提供了清晰动机：CNN 需要直接从原始 I/Q 序列中学习更丰富的局部和时序结构。
```

### English Summary

Traditional machine learning baselines perform much worse on RadioML 2016.10A
than on the synthetic dataset. The best traditional baseline, subset-based KNN
with `k=15`, achieves only 37.50% overall accuracy. The accuracy-by-SNR curve
shows that performance improves as SNR increases, but remains limited even at
high SNR. These results motivate CNN-based models that can learn richer
representations directly from raw I/Q sequences.
