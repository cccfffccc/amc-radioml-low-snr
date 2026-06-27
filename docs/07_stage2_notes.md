# Stage 2 学习笔记 / Stage 2 Study Notes

## English Summary

Stage 2 builds stronger traditional machine learning baselines for automatic
modulation classification (AMC). Using the same handcrafted statistical
features from Stage 1, we compared nearest-centroid, KNN, and Gaussian Naive
Bayes classifiers, analyzed confusion matrices, and performed a KNN
hyperparameter sweep.

## 1. 本阶段核心目标

Stage 2 的核心问题是：

```text
在不使用深度学习的情况下，传统机器学习方法能把 AMC 做到什么程度？
```

我们继续使用 Stage 1 的 synthetic I/Q dataset，并使用同一组 handcrafted features。

这样做的目的不是追求最终最高准确率，而是建立更扎实的 baseline，为后续 RadioML 和 CNN 模型提供参照。

## 2. 为什么要做 Traditional ML Baseline

如果直接训练 CNN，我们只能看到一个 CNN 结果，但很难判断它到底有多强。

传统机器学习 baseline 可以帮助回答：

- 简单手工特征本身是否有效？
- 不同传统分类器之间差异有多大？
- 哪些调制类别容易分开？
- 哪些错误需要更强模型解决？
- 后续 CNN 是否真的带来明显提升？

因此，traditional ML baseline 是后续深度学习实验的参照组。

## 3. 特征标准化 / Standardization

KNN 和 nearest-centroid 都依赖距离计算。

如果不同特征的数值尺度差异很大，尺度大的特征会主导距离计算。

例如：

```text
feature A range: 0 to 1
feature B range: 0 to 100
```

计算距离时，feature B 的影响会远大于 feature A，即使 feature A 对分类也很重要。

标准化的公式是：

```text
x_standardized = (x - mean) / std
```

标准化后，每个特征都变成以标准差为单位的相对偏移，距离计算更加公平。

## 4. Data Leakage

data leakage 指模型在训练或预处理阶段意外使用了测试集信息。

在标准化中，错误做法是：

```text
用 train + test 的全部数据计算 mean 和 std
```

这样测试集的分布信息会泄漏到训练流程中，使结果偏乐观。

正确做法是：

```text
只用训练集计算 train_mean 和 train_std
再用它们标准化训练集和测试集
```

公式：

```text
train_features = (train_features - train_mean) / train_std
test_features  = (test_features  - train_mean) / train_std
```

测试集应该模拟未来未知数据，所以不能参与训练阶段的任何统计量计算。

## 5. Nearest Centroid

Nearest-centroid classifier 的思想是：

```text
每个类别用一个中心点表示。
新样本离哪个类别中心最近，就预测为哪个类别。
```

优点：

- 简单
- 快速
- 容易解释

缺点：

- 每个类别只用一个全局中心表示
- 难以刻画复杂类别分布
- 对多簇结构或非线性边界表达能力弱

在本项目中，它作为最基础的 baseline。

## 6. KNN

KNN 是 K-Nearest Neighbors，K 近邻。

它的预测流程是：

```text
对每个测试样本，计算它到所有训练样本的距离。
找到最近的 k 个邻居。
根据这 k 个邻居的标签投票。
票数最多的类别就是预测结果。
```

KNN 是 lazy learning，因为训练阶段几乎不学习显式参数，而是保存训练样本，在预测时进行距离计算和投票。

优点：

- 能利用局部样本结构
- 决策边界可以是非线性的
- 比 nearest-centroid 更灵活

缺点：

- 预测速度较慢
- 对特征尺度敏感
- 对 k 值敏感
- 高维空间中可能效果下降

## 7. Gaussian Naive Bayes

Gaussian Naive Bayes 是一种概率分类器。

它的核心假设是：

```text
在给定类别的条件下，每个特征相互独立，并且每个特征服从高斯分布。
```

英文表达：

```text
Conditioned on a class, each feature is assumed to be independent and Gaussian distributed.
```

因此，它会对每个类别分别估计每个特征的：

- mean：均值
- variance：方差
- prior probability：先验概率

预测时，它会计算测试样本属于每个类别的 log probability，然后选择概率最大的类别。

可以这样理解：

```text
每个类别都有一套自己的特征画像。
新样本来了，就看它最像哪一类的画像。
```

## 8. Decision Boundary

decision boundary 是分类器在特征空间中划分类别区域的边界。

Nearest-centroid 通常形成线性边界，因为每个类别由一个中心点代表，两个类别之间的边界是到两个中心距离相等的点的集合。

KNN 可以形成非线性边界，因为它根据局部邻居投票，边界会随着训练样本的局部分布弯曲变化。

可以这样记：

```text
nearest-centroid: 每类一个中心，边界通常比较直。
KNN: 每个训练样本都可能影响局部投票，边界可以弯曲。
```

## 9. k 值的影响

KNN 中的 `k` 控制投票时使用多少个邻居。

当 `k` 太小时：

```text
模型过于依赖局部邻居，边界很灵活，但容易受噪声或异常点影响。
```

当 `k` 适中时：

```text
模型综合多个邻居的信息，预测更稳定。
```

当 `k` 太大时：

```text
远处样本也会参与投票，局部类别结构可能被平均掉，造成过度平滑。
```

本实验的 k 值扫描结果：

| k | Overall Accuracy |
|---:|---:|
| 1 | 0.8056 |
| 3 | 0.8287 |
| 5 | 0.8194 |
| 7 | 0.8380 |
| 11 | 0.8380 |
| 15 | 0.8435 |
| 21 | 0.8241 |

当前最优：

```text
k = 15, overall accuracy = 84.35%
```

## 10. Confusion Matrix

confusion matrix 用来分析模型具体错在哪里。

行表示真实类别：

```text
Rows = true labels
```

列表示预测类别：

```text
Columns = predicted labels
```

KNN k=5 的 confusion matrix：

```text
Rows=true, columns=predicted
          BPSK    QPSK   16QAM
  BPSK     345       4       3
  QPSK       9     283      83
 16QAM       4      92     257
```

可以看出：

- BPSK 基本能被稳定识别。
- QPSK 和 16QAM 之间存在明显互相混淆。

这说明手工统计特征仍然难以完整表达复杂星座结构。

## 11. Stage 2 实验结果

传统分类器整体准确率：

| Model | Overall Accuracy |
|---|---:|
| Nearest Centroid | 0.6861 |
| KNN k=5 | 0.8194 |
| Gaussian NB | 0.7417 |

KNN k=15 在 k 值扫描中取得更高结果：

```text
KNN k=15: 0.8435
```

## 12. Stage 2 结论

Stage 2 说明：

1. 手工统计特征确实包含有效的调制识别信息。
2. KNN 比 nearest-centroid 更能利用局部特征结构。
3. Gaussian NB 由于高斯分布和条件独立假设，表现介于 nearest-centroid 和 KNN 之间。
4. QPSK 与 16QAM 仍然是主要混淆类别。
5. 后续需要接入更真实的数据集，并使用 CNN 等模型直接从 I/Q 数据中学习更丰富的结构。

## 13. English Summary for Report

In Stage 2, traditional machine learning baselines were evaluated on the
synthetic I/Q dataset using handcrafted statistical features. KNN outperformed
nearest-centroid and Gaussian Naive Bayes, indicating that local feature
structure is useful for modulation classification. A KNN hyperparameter sweep
showed that `k=15` achieved the best overall accuracy of 84.35%. However, the
confusion matrix still shows strong confusion between QPSK and 16QAM, suggesting
that handcrafted global features are insufficient to fully capture detailed
constellation geometry. These results motivate the transition to real public
datasets and deep learning models that can learn directly from raw I/Q samples.

