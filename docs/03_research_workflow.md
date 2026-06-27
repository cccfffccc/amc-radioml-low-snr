# 研究流程 / Research Workflow

## English Summary

This project follows a small but professional research workflow: define the
problem, understand the data, build a baseline, evaluate correctly, make one
controlled improvement, and record every experiment.

## 1. 定义问题 / Define the Problem

不专业的表述：

```text
I want to use deep learning on wireless signals.
```

这个说法太泛，别人听不出你具体解决什么问题。

更专业的表述：

```text
I want to classify modulation types from raw I/Q samples and evaluate how robust
the classifier is under different SNR conditions.
```

中文对应：

```text
我希望从原始 I/Q 信号中识别调制方式，并评估分类器在不同 SNR 条件下的鲁棒性。
```

好的研究问题应该包括：

- 输入是什么
- 输出是什么
- 评价指标是什么
- 关心的实验条件是什么

## 2. 理解数据 / Understand the Data

建模之前，先回答这些问题：

- 一个 sample 是什么？
- 一个 label 是什么？
- input shape 是什么？
- SNR 在这个数据集中是什么意思？
- train/test 是否正确划分？

在本项目中：

```text
one example = 128 complex I/Q samples
input shape = (2, 128)
label = modulation type
```

中文解释：

- 一个样本是一段长度为 128 的复数 I/Q 信号
- 输入张量形状是 `(2, 128)`，其中 2 表示 I 和 Q 两个通道
- 标签是调制方式，比如 BPSK、QPSK、16QAM

## 3. 建立 Baseline / Build a Baseline

baseline 是一个简单但可靠的参照方法。

它可以帮助我们回答：

- 这个任务是否可学？
- 简单方法能达到什么水平？
- 哪些情况已经比较容易？
- 哪些情况需要更强模型？

在 Stage 1 中，我们使用：

- handcrafted features：手工特征
- nearest-centroid classifier：最近质心分类器

这不是最终方法，而是为了建立参照点。

## 4. 正确评估 / Evaluate Correctly

对于 AMC 项目，一个 overall accuracy 不够。

你应该报告：

- overall accuracy：整体准确率
- accuracy by SNR：不同 SNR 下的准确率
- confusion matrix：混淆矩阵
- error analysis：错误分析

最重要的问题往往不是：

```text
What is the best accuracy?
```

而是：

```text
Where does the method fail, and why?
```

也就是：

```text
模型在哪里失败？为什么失败？
```

## 5. 做一个受控改进 / Make One Controlled Improvement

每次只改一个主要因素。

好的实验设计：

```text
Baseline CNN vs CNN with phase-rotation data augmentation.
```

中文解释：

```text
只比较“是否加入相位旋转数据增强”这一件事。
```

不好的实验设计：

```text
Changed model, optimizer, data split, preprocessing, and loss function together.
```

如果同时改模型、优化器、数据划分、预处理和损失函数，你最后无法判断到底是哪一个因素带来了变化。

## 6. 记录每个实验 / Record Every Experiment

每个正式实验都应该包括：

- Experiment ID：实验编号
- Question：实验问题
- Setup：实验设置
- Result：实验结果
- Conclusion：实验结论

这个习惯非常重要。它会让你的项目从“随便跑代码”变成“可复现的研究过程”。

