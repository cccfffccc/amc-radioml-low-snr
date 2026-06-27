# 学习路线 / Learning Path

## English Summary

The project is divided into four phases: signal intuition, baseline thinking,
deep learning, and research-style extension. Each phase has clear concepts,
coding tasks, and expected outputs.

## Phase 1：信号直觉 / Signal Intuition

第一阶段的目标不是训练模型，而是看懂数据。

你需要能解释：

- I/Q data 表示什么
- 为什么调制符号会形成 constellation，也就是星座图
- 为什么 noise 会让星座点扩散
- SNR 是什么
- AWGN 是什么

你需要掌握的最低实践能力：

- 生成 BPSK、QPSK、16QAM 符号
- 给信号加入 AWGN 噪声
- 绘制 waveform，也就是波形图
- 绘制 constellation diagram，也就是星座图

这一阶段的判断标准是：

```text
你看到一张星座图时，能大致说出它对应什么调制方式，以及噪声强不强。
```

## Phase 2：Baseline 思维 / Baseline Thinking

在上深度学习之前，必须先建立一个简单 baseline。

baseline 的作用是：

- 判断任务是否可学
- 判断简单方法能做到什么程度
- 找出哪些类别容易识别
- 找出哪些类别需要更强模型

你需要学习：

- feature extraction：特征提取
- classifier：分类器
- confusion matrix：混淆矩阵
- error analysis：错误分析

专业项目里，baseline 不是“低级方法”，而是研究的参照物。

当前项目在 Phase 2 中已经完成：

- nearest-centroid baseline
- KNN baseline
- Gaussian Naive Bayes baseline
- KNN k 值扫描
- accuracy by SNR 分析
- confusion matrix 分析

这些结果说明，手工统计特征能够捕捉一部分调制差异，但对 QPSK 和 16QAM 这类更复杂星座结构仍然存在明显混淆。

## Phase 3：深度学习 / Deep Learning

只有在你理解信号和 baseline 之后，才开始训练 CNN/LSTM。

在进入深度学习之前，下一步需要先接入 RadioML 公开数据集，完成真实数据读取、格式检查、样本可视化和数据划分。

## Phase 2.5：公开数据集接入 / Public Dataset Integration

在进入 CNN 之前，需要先完成 RadioML 2016.10A 数据接入。

你需要能解释：

- RadioML 数据文件是什么格式
- key `(modulation, snr)` 表示什么
- 每个 I/Q 样本的 shape 是什么
- 数据集中有哪些 modulation classes
- 数据集中有哪些 SNR values
- synthetic dataset 和 RadioML dataset 有什么区别

本阶段目标不是训练模型，而是保证数据来源、数据结构和样本可视化都清楚可复现。

你需要学习：

- I/Q 数据的 input tensor shape
- train/validation/test split
- accuracy by SNR
- confusion matrix analysis
- overfitting and generalization

这一阶段的重点不是盲目堆模型，而是回答：

```text
深度学习模型相比 baseline 到底提升在哪里？
它在低 SNR 下是否更稳？
它主要还会混淆哪些类别？
```

## Phase 4：研究式扩展 / Research-Style Extension

最后做一个小改进，并用受控实验验证。

好的改进例子：

- phase rotation data augmentation：相位旋转数据增强
- robust training at low SNR：低信噪比鲁棒训练
- residual CNN block：残差 CNN 模块
- lightweight attention module：轻量注意力模块

不好的改进例子：

- 一次性改很多东西
- 复制一个很大的模型但讲不清楚
- 只报告最好的 accuracy
- 不做 ablation study

最终你要学会的不只是“跑模型”，而是：

```text
提出问题，设计实验，分析结果，形成结论。
```
