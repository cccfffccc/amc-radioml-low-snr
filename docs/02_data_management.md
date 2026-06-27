# 数据管理 / Data Management

## English Summary

This document defines how datasets should be stored, recorded, and processed.
Raw data, processed data, scripts, and experiment results must be kept separate
to make the project reproducible.

## 基本规则 / Rules

1. 下载的原始数据放在 `data/raw/`。
2. 转换或清洗后的数据放在 `data/processed/`。
3. 不要把大型数据集提交到 Git。
4. 每个数据集都要记录来源、版本、下载时间和预处理方式。
5. 不要直接修改 raw data，所有处理都通过脚本生成新文件。

专业项目里，数据管理非常重要。很多实验结果无法复现，问题不是模型，而是数据版本和预处理过程没有记录清楚。

## 当前合成数据集 / Synthetic Dataset

第一个本地数据集由下面的脚本生成：

```text
scripts/01_generate_synthetic_iq.py
```

它包含：

- Modulations：BPSK、QPSK、16QAM
- SNR values：-4、0、4、8、12、16 dB
- Samples per example：每个样本固定长度 128

这个数据集是故意设计得比较简单的。它的目的不是追求真实复杂度，而是让你先完整走通：

```text
生成数据 -> 可视化 -> 提取特征 -> 训练 baseline -> 评估结果
```

## 后续 RadioML 数据集 / RadioML Dataset Later

后面接入真实公开数据集 RadioML 时，需要记录如下信息：

```text
Dataset:
Source:
Downloaded date:
Original filename:
Classes:
SNR range:
Preprocessing:
Train/validation/test split:
```

中文解释：

- Dataset：数据集名称
- Source：数据来源
- Downloaded date：下载日期
- Original filename：原始文件名
- Classes：类别列表
- SNR range：信噪比范围
- Preprocessing：预处理方式
- Train/validation/test split：训练集、验证集、测试集划分方式

## 为什么要这样记录

因为最终报告里你需要写清楚：

```text
The dataset contains ...
The input shape is ...
The SNR range is ...
The data were split into training, validation, and test sets by ...
```

如果现在不记录，后面写报告和复现实验会非常痛苦。

