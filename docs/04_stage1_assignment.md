# Stage 1 作业 / Stage 1 Assignment

## English Summary

Stage 1 focuses on building intuition for I/Q signals. You will generate a
synthetic dataset, visualize constellations and waveforms, run a simple
baseline, and explain the first confusion matrix.

## 目标 / Goal

本阶段目标是：

```text
理解 I/Q 信号的基本形式，并完成第一个可复现 baseline。
```

注意，这一阶段不是为了追求高准确率，而是为了看懂：

- 数据长什么样
- 噪声如何影响信号
- baseline 如何建立
- confusion matrix 如何分析

## 需要运行的命令 / What You Should Run

在 PowerShell 中运行：

```powershell
cd D:\CodexProjects\amc-radioml-project
$env:PYTHONPATH="D:\CodexProjects\amc-radioml-project\src"
python scripts\01_generate_synthetic_iq.py
python scripts\02_visualize_iq.py
python scripts\03_nearest_centroid_baseline.py
python scripts\04_plot_snr_effect.py
```

## 需要观察的图片 / What You Should Observe

打开这些图片：

- `reports/figures/synthetic_constellations_snr12.png`
- `reports/figures/synthetic_qpsk_waveform_snr8.png`
- `reports/figures/synthetic_snr_effect_constellations.png`

观察时思考：

1. 为什么 BPSK 主要有两个星座点簇？  
   Why does BPSK mainly have two clusters?

2. 为什么 QPSK 有四个星座点簇？  
   Why does QPSK have four clusters?

3. 为什么 16QAM 的点分布更分散？  
   Why is 16QAM more spread out?

4. 当 SNR 降低时，星座点会发生什么变化？  
   What happens to constellation points when SNR decreases?

5. 为什么简单特征可能会混淆 QPSK 和 16QAM？  
   Why might QPSK and 16QAM be confused by simple features?

## 你需要写的短笔记 / Short Notes You Should Write

用你自己的话写 5-10 句话，可以先写中文，但保留关键英文术语。

参考模板：

```text
I/Q data 表示 ...
SNR 表示 ...
BPSK、QPSK 和 16QAM 的区别在于 ...
baseline 结果说明 ...
下一阶段的方法应该改进 ...
```

写笔记的目的不是完成作业，而是训练你以后面试时能讲清楚项目。

## 预期 baseline 结果 / Expected Baseline Result

数字可能有轻微变化，但典型结果是：

```text
Overall accuracy: around 0.68
Main confusion: QPSK and 16QAM
```

这是可以接受的。当前 baseline 故意设计得简单，它的作用是给后续更强模型提供参照。

## 阶段完成标准 / Submission to Yourself

进入 Stage 2 之前，你应该完成：

- 生成 synthetic dataset
- 打开并理解星座图和波形图
- 跑通 baseline
- 在 `experiments/experiment_log.md` 中补充或阅读 E001
- 写一段 confusion matrix 分析

如果你能解释下面这句话，就说明 Stage 1 基本过关：

```text
The baseline separates BPSK reasonably well, but it often confuses QPSK and
16QAM because simple global features cannot fully capture constellation
structure.
```

中文意思：

```text
baseline 对 BPSK 的区分还不错，但经常混淆 QPSK 和 16QAM，因为简单全局特征不能充分刻画星座结构。
```
