# 项目简介 / Project Brief

## English Summary

This project studies automatic modulation classification (AMC). Given a short
sequence of wireless I/Q samples, the goal is to predict the modulation type and
analyze how classification performance changes under different SNR levels.

## 背景 / Background

自动调制识别，英文是 Automatic Modulation Classification，简称 AMC。

它要解决的问题是：

```text
接收到一段无线信号后，自动判断这段信号使用了哪一种调制方式。
```

这个任务在很多通信场景中都有价值，例如：

- spectrum monitoring：频谱监测
- cognitive radio：认知无线电
- interference analysis：干扰分析
- intelligent receiver：智能接收机

在本项目中，每一个样本是一段 I/Q 信号。

I/Q 的含义是：

- I：in-phase component，同相分量
- Q：quadrature component，正交分量

二者可以组成一个复基带信号：

```text
x[n] = I[n] + jQ[n]
```

你可以先把 I/Q 理解成“从无线信号中提取出来、方便计算机处理的二维表示”。后面我们会通过星座图把它看得更直观。

## 核心任务 / Core Task

输入：

- 一小段 I/Q 采样序列

输出：

- 预测的调制类别，例如 BPSK、QPSK、16QAM

用机器学习语言描述，就是：

```text
input:  I/Q samples
output: modulation class
task:   multi-class classification
```

## 关键评价问题 / Key Evaluation Questions

做这个项目时，不要只问“准确率是多少”。更专业的问法是：

1. 分类器的整体准确率是多少？  
   What is the overall accuracy?

2. 哪些调制方式最容易互相混淆？  
   Which modulation types are often confused?

3. 随着 SNR 降低，模型性能如何变化？  
   How does performance change as SNR decreases?

4. 模型是真的学到了信号结构，还是只记住了简单模式？  
   Does the model learn signal structure or memorize easy patterns?

## 最终成果 / Final Deliverables

项目完成后，应该沉淀出这些成果：

- 一个结构清晰的项目仓库
- 可复现的训练和评估脚本
- 星座图、accuracy-SNR 曲线、confusion matrix
- 一份 3-5 页英文项目报告
- 可写进 CV 的英文项目描述

最终你应该能在面试里讲清楚：

```text
我研究了什么问题？
我用了什么数据？
我建立了什么 baseline？
我如何评估模型？
我发现了哪些失败情况？
我做了什么改进？
```

