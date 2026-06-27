# Stage 1 学习笔记 / Stage 1 Study Notes

## English Summary

Stage 1 builds the basic intuition for automatic modulation classification
(AMC). We generated synthetic I/Q signals, added AWGN noise at different SNR
levels, visualized constellation diagrams, and evaluated a simple baseline
classifier.

## 1. 本阶段核心目标

本阶段不是为了训练复杂模型，而是为了理解自动调制识别项目的基本对象：

```text
I/Q 信号 -> 调制方式 -> 分类任务
```

更具体地说，本阶段要建立三点直觉：

1. 不同调制方式在 I/Q 平面上具有不同几何结构。
2. SNR 会影响星座点的扩散程度，从而影响分类难度。
3. 简单 baseline 可以作为后续深度学习模型的参照。

## 2. I/Q 信号

在数字通信中，接收信号常用复基带形式表示：

```text
x[n] = I[n] + jQ[n]
```

其中：

- I：in-phase component，同相分量
- Q：quadrature component，正交分量
- I/Q data：复基带信号的二维表示

在星座图中：

```text
x-axis = I
y-axis = Q
```

每个点代表一个复数采样点或调制符号附近的采样结果。

## 3. 调制方式的星座结构

### BPSK

BPSK 的理想符号主要是：

```text
-1, +1
```

因此在 I/Q 平面上主要表现为 I 轴上的两个点簇。

### QPSK

QPSK，也可以理解为 4PSK，有 4 个理想星座点：

```text
1 + j, 1 - j, -1 + j, -1 - j
```

归一化后，这四个点分布在四个象限。

### 16QAM

16QAM 在 I 和 Q 两个方向上都有多个幅度电平：

```text
I levels: -3, -1, 1, 3
Q levels: -3, -1, 1, 3
```

因此共有：

```text
4 x 4 = 16
```

个理想星座点，整体呈网格状或矩形分布。

## 4. SNR 与 AWGN

SNR 是 Signal-to-Noise Ratio，信噪比，表示信号功率与噪声功率的比值。

代码中的核心关系是：

```text
snr_linear = 10 ** (snr_db / 10)
noise_power = signal_power / snr_linear
```

因此：

```text
SNR 越大 -> snr_linear 越大 -> noise_power 越小 -> 星座点越集中
SNR 越小 -> noise_power 越大 -> 星座点越分散 -> 分类越困难
```

AWGN 是 Additive White Gaussian Noise，加性白高斯噪声，是通信仿真中常见的基础噪声模型。

## 5. Baseline 的意义

baseline 是一个简单、可复现的参照方法。

它的作用不是达到最高准确率，而是回答：

```text
不用复杂模型，简单方法能做到什么程度？
```

本阶段使用的 baseline 是：

```text
handcrafted features + nearest-centroid classifier
```

中文解释：

```text
手工统计特征 + 最近质心分类器
```

这个 baseline 会先从每段 I/Q 信号中提取简单统计特征，再判断该样本最接近哪个类别的中心。

## 6. 当前提取的简单特征

代码中从 I/Q 信号中提取了 9 个简单特征：

- amplitude mean：幅度均值
- amplitude std：幅度标准差
- amplitude max：最大幅度
- I mean：I 分量均值
- I std：I 分量标准差
- Q mean：Q 分量均值
- Q std：Q 分量标准差
- mean cos(phase)：相位余弦均值
- mean sin(phase)：相位正弦均值

这些特征能描述信号的整体统计性质，但不能完整表达星座图中的几何结构，例如点簇数量、点簇间距和网格形状。

## 7. Stage 1 实验观察

本阶段生成了 BPSK、QPSK 和 16QAM 三类合成 I/Q 信号，并在不同 SNR 条件下加入 AWGN 噪声。

从星座图可以观察到：

- BPSK 主要形成两个点簇。
- QPSK 主要形成四个点簇。
- 16QAM 呈现更复杂的网格状或矩形分布。
- 随着 SNR 增大，星座点更加集中。
- 随着 SNR 降低，星座点明显扩散，不同调制结构更难区分。

## 8. Baseline 结果与解释

当前 baseline 的整体准确率为：

```text
Overall accuracy = 0.6861 = 68.61%
```

随机猜测 3 类任务的准确率约为：

```text
1 / 3 = 33.33%
```

因此，68.61% 说明简单统计特征确实捕捉到了一部分调制差异。

但 confusion matrix 显示，模型容易混淆 QPSK 和 16QAM。这说明当前简单统计特征不足以稳定刻画星座图结构，后续需要更强的特征提取方法或直接从原始 I/Q 数据中学习。

## 9. 可用于报告的中文总结

在 Stage 1 中，我使用合成 I/Q 数据生成了 BPSK、QPSK 和 16QAM 三类调制信号，并在不同 SNR 条件下加入 AWGN 噪声。通过星座图可以观察到，不同调制方式在 I/Q 平面上具有不同的几何结构：BPSK 主要形成两个点簇，QPSK 形成四个点簇，16QAM 则呈现更复杂的网格状或矩形分布。随着 SNR 增大，星座点逐渐集中；随着 SNR 降低，噪声使星座点扩散，调制结构变得更难区分。

当前 baseline 使用幅度、I/Q 分量和相位方向相关的简单统计特征，并采用 nearest-centroid classifier 进行分类。实验结果显示 overall accuracy 为 68.61%。该结果说明简单统计特征能够捕捉部分调制差异，但仍然不足以完整表达星座图结构，因此容易混淆 QPSK 和 16QAM。后续需要引入更强的特征提取方法或深度学习模型来提升分类性能。

## 10. English Summary for Report

In Stage 1, synthetic I/Q signals were generated for BPSK, QPSK, and 16QAM under
different SNR levels with AWGN noise. The constellation diagrams show that
different modulation types have distinct geometric structures in the I/Q plane.
As SNR increases, constellation points become more concentrated around their
ideal symbol locations. As SNR decreases, noise spreads the points and makes
classification more difficult.

The baseline extracts simple statistical features from amplitude, I/Q
components, and phase directions, followed by a nearest-centroid classifier. It
achieves an overall accuracy of 68.61%, indicating that simple global features
capture part of the modulation structure but are insufficient to reliably
distinguish QPSK from 16QAM.

