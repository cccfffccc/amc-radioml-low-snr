# Stage 2 传统机器学习 Baseline / Traditional ML Baselines

## English Summary

Stage 2 compares several traditional machine learning baselines on the synthetic
I/Q dataset using the same handcrafted features from Stage 1. The goal is to
build stronger reference models before moving to RadioML and deep learning.

## 1. 本阶段目标

Stage 2 的核心问题是：

```text
如果暂时不用深度学习，只使用传统机器学习方法，AMC 能做到什么程度？
```

本阶段会继续使用 Stage 1 的合成数据集和 9 个手工统计特征，然后比较多个传统分类器。

## 2. 为什么要做传统机器学习 baseline

直接上 CNN 当然可以，但这样会缺少参照。

传统 baseline 的作用是：

- 给 CNN 提供比较对象
- 判断手工特征本身是否有效
- 分析哪些类别靠简单方法已经能分开
- 分析哪些类别必须依赖更强的表示学习方法

如果后续 CNN 的表现只比传统 baseline 略好，就说明 CNN 的价值有限；如果 CNN 在低 SNR 或复杂类别上明显更好，结论就更有说服力。

## 3. 当前比较的方法

由于当前 Python 环境还没有 `scikit-learn`，本阶段先实现纯 NumPy 版本：

- Nearest Centroid：最近质心分类器
- KNN k=5：K 近邻分类器
- Gaussian NB：高斯朴素贝叶斯

后续配置好 `scikit-learn` 后，可以继续加入：

- SVM
- Random Forest
- Logistic Regression

## 4. 使用的特征

本阶段沿用 Stage 1 的 9 个 handcrafted features：

- amplitude mean
- amplitude standard deviation
- amplitude maximum
- I-component mean
- I-component standard deviation
- Q-component mean
- Q-component standard deviation
- mean cos(phase)
- mean sin(phase)

所有特征都会先用训练集统计量进行 standardization：

```text
standardized_feature = (feature - train_mean) / train_std
```

注意：标准化参数只能从训练集计算，不能从测试集计算，否则会造成 data leakage。

## 5. 评估方式

本阶段继续报告：

- overall accuracy：整体准确率
- accuracy by SNR：不同 SNR 下的准确率
- confusion matrix：混淆矩阵

这和后续 CNN baseline 保持一致，方便横向比较。

## 6. 运行方式

在 PowerShell 中运行：

```powershell
cd D:\CodexProjects\amc-radioml-project
$env:PYTHONPATH="D:\CodexProjects\amc-radioml-project\src"
python scripts\05_traditional_ml_baselines.py
```

运行后会生成：

- `experiments/stage2_traditional_ml_results.csv`
- `reports/figures/traditional_ml_accuracy_by_snr.png`
- `reports/figures/traditional_ml_confusion_matrix_*.png`

如果要进一步分析 KNN 中 `k` 值的影响，运行：

```powershell
python scripts\06_knn_k_sweep.py
```

运行后会生成：

- `experiments/stage2_knn_k_sweep_results.csv`
- `reports/figures/knn_k_sweep_overall_accuracy.png`
- `reports/figures/knn_k_sweep_accuracy_by_snr.png`

## 7. 本阶段应掌握的概念

你需要能解释：

```text
为什么 KNN 可能比 nearest-centroid 更强？
为什么 Gaussian NB 对特征分布有更强假设？
为什么同一模型要同时看 overall accuracy 和 accuracy by SNR？
为什么测试集不能参与特征标准化？
```

## 8. 当前实验结果 / Current Results

本阶段已完成三种传统 baseline 对比：

| Model | Overall Accuracy |
|---|---:|
| Nearest Centroid | 0.6861 |
| KNN k=5 | 0.8194 |
| Gaussian NB | 0.7417 |

KNN k=5 当前表现最好，整体准确率达到：

```text
0.8194 = 81.94%
```

Accuracy by SNR:

| SNR (dB) | Nearest Centroid | KNN k=5 | Gaussian NB |
|---:|---:|---:|---:|
| -4 | 0.4907 | 0.6025 | 0.3913 |
| 0 | 0.6000 | 0.6324 | 0.5297 |
| 4 | 0.8514 | 0.7429 | 0.6286 |
| 8 | 0.7696 | 0.9267 | 0.9843 |
| 12 | 0.6845 | 0.9840 | 0.9679 |
| 16 | 0.7017 | 0.9945 | 0.8895 |

生成的结果文件：

- `experiments/stage2_traditional_ml_results.csv`
- `reports/figures/traditional_ml_accuracy_by_snr.png`
- `reports/figures/traditional_ml_confusion_matrix_knn_k5.png`

## 9. 结果分析 / Result Analysis

KNN k=5 明显优于 nearest-centroid，说明同样使用手工统计特征时，更灵活的分类边界可以带来明显提升。

从 accuracy-SNR 曲线可以看到，KNN 的性能整体随 SNR 增大而提高，这符合通信直觉：

```text
SNR 越高 -> 噪声越弱 -> 星座结构越清晰 -> 分类越容易
```

KNN 的 confusion matrix 显示：

- BPSK 基本可以被稳定识别。
- QPSK 和 16QAM 仍然存在明显互相混淆。

这说明传统机器学习方法已经能利用一部分特征结构，但对于更复杂的星座几何关系仍然有限。后续进入 CNN 时，重点不是单纯追求更高 overall accuracy，而是观察 CNN 是否能更好区分 QPSK 和 16QAM，并在低 SNR 下保持更好的鲁棒性。

## 10. English Summary for Report

In Stage 2, three traditional machine learning baselines were evaluated using
the handcrafted statistical features from Stage 1. KNN with k=5 achieved the
best overall accuracy of 81.94%, outperforming nearest-centroid and Gaussian
Naive Bayes. The accuracy-by-SNR curve shows that KNN performance generally
improves as SNR increases, which is consistent with the constellation
visualization. However, the confusion matrix indicates that QPSK and 16QAM are
still frequently confused, suggesting that handcrafted global features are not
sufficient to fully capture detailed constellation geometry.

## 11. KNN 中 k 值的影响 / KNN Hyperparameter Sweep

为了进一步理解 KNN，本阶段比较了不同 `k` 值：

```text
k = 1, 3, 5, 7, 11, 15, 21
```

Overall accuracy:

| k | Overall Accuracy |
|---:|---:|
| 1 | 0.8056 |
| 3 | 0.8287 |
| 5 | 0.8194 |
| 7 | 0.8380 |
| 11 | 0.8380 |
| 15 | 0.8435 |
| 21 | 0.8241 |

当前最优结果：

```text
k = 15, overall accuracy = 0.8435
```

生成的结果文件：

- `experiments/stage2_knn_k_sweep_results.csv`
- `reports/figures/knn_k_sweep_overall_accuracy.png`
- `reports/figures/knn_k_sweep_accuracy_by_snr.png`

### 结果解释

`k` 控制 KNN 使用多少个邻居进行投票。

当 `k` 很小时，例如 `k=1`：

```text
模型非常依赖最近的单个样本，局部性强，但容易受噪声或异常样本影响。
```

当 `k` 适中时，例如 `k=7` 到 `k=15`：

```text
模型会综合更多邻居的信息，预测更平滑，对噪声更稳定。
```

当 `k` 过大时，例如 `k=21`：

```text
模型可能过度平滑，局部类别边界被弱化，因此整体准确率下降。
```

从 accuracy-by-SNR 图可以看出，高 SNR 下不同 `k` 的差异较小，因为星座结构本身已经很清楚；中低 SNR 下，不同 `k` 的差异更明显，因为噪声会让局部邻居关系变得不稳定。

### English Summary

The KNN hyperparameter sweep shows that the choice of `k` affects the balance
between local sensitivity and smoothing. Small `k` values rely heavily on local
neighbors and can be sensitive to noise, while moderate `k` values provide more
stable voting. In this experiment, `k=15` achieves the best overall accuracy of
84.35%. However, overly large `k` may over-smooth the decision boundary and
reduce performance.

## 12. 决策边界 / Decision Boundary

分类器的本质是在特征空间中划分区域。

假设我们只使用两个特征：

```text
x-axis: amplitude mean
y-axis: amplitude std
```

每一个样本都可以看作二维平面上的一个点。分类器会把这个平面划成不同区域：

```text
落在这个区域 -> 预测 BPSK
落在那个区域 -> 预测 QPSK
落在另一个区域 -> 预测 16QAM
```

这些区域之间的分界线就叫：

```text
decision boundary，决策边界
```

### Nearest Centroid 的线性边界

Nearest-centroid classifier 用每一类的一个中心点代表整个类别。

预测时：

```text
新样本离哪个类别中心最近，就预测为哪个类别。
```

对于两个类别来说，分界线是到两个类别中心距离相等的点的集合。在二维平面中，这条线就是两个中心连线的垂直平分线，因此是线性的。

在更高维空间中，这种边界对应 hyperplane，也就是超平面。

因此，nearest-centroid 的表达能力相对有限：

```text
每类只用一个全局中心表示，难以刻画复杂、多簇或弯曲的类别分布。
```

### KNN 的非线性边界

KNN 不把每个类别压缩成一个中心，而是保留所有训练样本。

预测时：

```text
找到测试样本附近的 k 个邻居，由这些邻居投票决定类别。
```

因此，KNN 的预测依赖局部样本分布。只要训练样本分布足够复杂，KNN 的决策边界就可以弯曲、变化，形成非线性边界。

可以这样理解：

```text
nearest-centroid: 每类一个中心，边界通常比较直。
KNN: 每个训练样本都可能影响局部投票，边界可以弯曲。
```

### k 太小与 k 太大的区别

当 `k` 很小时，例如 `k=1`：

```text
模型只看最近的单个邻居，边界非常灵活，但也容易受噪声点或异常样本影响。
```

当 `k` 适中时，例如 `k=7` 到 `k=15`：

```text
模型综合更多邻居投票，预测更稳定，对噪声更鲁棒。
```

当 `k` 过大时：

```text
邻居范围变得太大，远处样本也参与投票，局部类别结构可能被平均掉。
```

这就是所谓：

```text
over-smoothing the decision boundary，过度平滑决策边界
```

中文可以理解为：

```text
原本局部区域里清晰的类别边界，被太多远处样本的投票冲淡了。
```

### English Summary

The decision boundary is the surface that separates different predicted classes
in the feature space. Nearest-centroid classifiers usually produce linear
boundaries because each class is represented by a single centroid. KNN can
produce nonlinear boundaries because predictions depend on local neighborhood
structure. A small `k` leads to highly flexible but noisy boundaries, while a
very large `k` over-smooths the boundary and weakens local class structure.
