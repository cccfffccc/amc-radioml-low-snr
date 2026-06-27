# Stage 3 RadioML 数据集接入 / RadioML Dataset Integration

## English Summary

Stage 3 moves the project from synthetic data to the public RadioML 2016.10A
dataset. The goal is to inspect the dataset structure, verify modulation classes
and SNR values, visualize real I/Q examples, and prepare for CNN-based
experiments.

## 1. 本阶段目标

Stage 3 的核心问题是：

```text
真实公开数据集 RadioML 2016.10A 与我们前面使用的 synthetic dataset 有什么不同？
```

本阶段不急着训练 CNN，而是先完成数据接入和数据理解。

## 2. 数据放置位置

请将 RadioML 2016.10A 数据文件放到：

```text
D:\CodexProjects\amc-radioml-project\data\raw\radioml2016_10a
```

期望文件名：

```text
RML2016.10a_dict.pkl
```

项目不会把原始数据提交到 Git，也不会直接修改 raw data。

## 3. 推荐数据来源

常见来源：

- DeepSig RadioML datasets page
- Kaggle mirror for RadioML 2016.10A

如果使用 Kaggle，通常需要登录账号后手动下载数据文件。

## 4. 数据结构预期

RadioML 2016.10A 常见格式是 Python pickle dictionary：

```text
key   = (modulation, snr)
value = I/Q samples
```

其中：

```text
modulation: 调制方式，例如 BPSK, QPSK, QAM16
snr: SNR 数值，例如 -20, -18, ..., 18
sample shape: 通常为 (2, 128)
```

具体结构以本地检查脚本输出为准。

## 5. 运行数据检查

在 PowerShell 中运行：

```powershell
cd D:\CodexProjects\amc-radioml-project
$env:PYTHONPATH="D:\CodexProjects\amc-radioml-project\src"
python scripts\07_inspect_radioml.py
```

如果数据文件存在，脚本会生成：

- `experiments/radioml2016_10a_summary.json`
- `experiments/radioml2016_10a_key_summary.csv`

如果数据文件不存在，脚本会提示应该把文件放到哪里。

## 6. 可视化真实样本

数据检查通过后运行：

```powershell
python scripts\08_visualize_radioml_examples.py
```

生成图片：

```text
reports/figures/radioml2016_10a_example_constellations.png
```

这张图用于观察不同 modulation 和不同 SNR 下真实 I/Q 样本的形态。

## 7. 生成 processed dataset

为了后续训练模型，需要把原始 dictionary 转换成统一数组格式：

```text
x: I/Q samples, shape = (num_examples, 2, 128)
y: modulation label indices
snr: SNR label for each example
classes: modulation class names
```

运行：

```powershell
python scripts\09_prepare_radioml_dataset.py
python scripts\10_check_processed_radioml.py
```

生成文件：

- `data/processed/radioml2016_10a/radioml2016_10a_dataset.npz`
- `data/processed/radioml2016_10a/label_mapping.json`

## 8. 构建 train / validation / test split

模型训练前，需要构建固定的数据划分。

本项目采用：

```text
70% train
15% validation
15% test
```

划分方式：

```text
stratified by class and SNR
```

中文解释：

```text
对每个 (modulation class, SNR) 组合分别划分 70/15/15。
```

这样可以保证每个调制类别和每个 SNR 在训练集、验证集、测试集中都保持平衡。

运行：

```powershell
python scripts\11_create_radioml_splits.py
python scripts\12_check_radioml_splits.py
```

生成文件：

- `data/processed/radioml2016_10a/splits_seed42.npz`
- `data/processed/radioml2016_10a/splits_seed42_summary.json`

## 9. Stage 3 完成标准

进入 CNN baseline 前，需要完成：

- 原始数据已放入 `data/raw/radioml2016_10a/`
- `07_inspect_radioml.py` 能成功读取数据
- 已生成数据 summary JSON/CSV
- 已确认 modulation classes 和 SNR range
- 已画出 RadioML 样本星座图
- 已生成 processed dataset
- 已保存 label mapping
- 已生成固定 train/val/test split
- 已检查 split 覆盖全数据且无重复
- 已记录数据来源和下载时间

## 10. 当前数据检查结果 / Current Inspection Result

本项目已成功读取 RadioML 2016.10A 数据文件：

```text
data/raw/radioml2016_10a/RML2016.10a_dict.pkl
```

数据结构检查结果：

| Item | Value |
|---|---:|
| Number of keys | 220 |
| Number of modulation classes | 11 |
| Number of SNR values | 20 |
| Total examples | 220000 |
| Total array size | 214.84 MB |

Modulation classes:

```text
8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM
```

SNR values:

```text
-20, -18, -16, -14, -12, -10, -8, -6, -4, -2,
0, 2, 4, 6, 8, 10, 12, 14, 16, 18
```

每个 `(modulation, snr)` key 下有：

```text
1000 examples, each with shape (2, 128), dtype float32
```

已生成结果文件：

- `experiments/radioml2016_10a_summary.json`
- `experiments/radioml2016_10a_key_summary.csv`
- `reports/figures/radioml2016_10a_example_constellations.png`

Processed dataset:

```text
data/processed/radioml2016_10a/radioml2016_10a_dataset.npz
```

Processed data shape:

```text
x shape: (220000, 2, 128), dtype=float32
y shape: (220000,), dtype=int64
snr shape: (220000,), dtype=int64
```

Class counts:

```text
Each modulation class has 20000 examples.
```

SNR counts:

```text
Each SNR value has 11000 examples.
```

Label mapping:

| Index | Class |
|---:|---|
| 0 | 8PSK |
| 1 | AM-DSB |
| 2 | AM-SSB |
| 3 | BPSK |
| 4 | CPFSK |
| 5 | GFSK |
| 6 | PAM4 |
| 7 | QAM16 |
| 8 | QAM64 |
| 9 | QPSK |
| 10 | WBFM |

Split strategy:

```text
stratified by class and SNR
train / val / test = 70% / 15% / 15%
```

Split sizes:

```text
train: 154000
val:    33000
test:   33000
```

## 11. 初步观察 / Initial Observation

RadioML 样本的 I/Q 散点图不像 Stage 1 中合成数据那样呈现非常理想的星座点。这是正常现象。

原因包括：

- RadioML 样本是长度为 128 的 I/Q 时间序列。
- 数据中包含更真实的信号处理和信道因素。
- 低 SNR 下噪声会明显掩盖调制结构。
- 某些调制类型并不一定能通过单个样本散点图直接看出理想星座结构。

这说明后续 CNN 不能只依赖“肉眼看星座图”，而要从原始 I/Q 序列中学习更复杂的时序和统计结构。

## 12. English Summary for Report

In Stage 3, the project transitions from synthetic I/Q data to the public
RadioML 2016.10A dataset. The dataset is inspected as a dictionary indexed by
modulation type and SNR value. Summary files are generated to record the class
list, SNR range, sample shape, and total number of examples. Example
constellation plots are then created to compare real RadioML samples with the
synthetic signals used in earlier stages.

The loaded RadioML 2016.10A dataset contains 11 modulation classes, 20 SNR
levels, and 220,000 examples in total. Each modulation-SNR pair contains 1,000
examples with shape `(2, 128)`. Initial visualizations show that RadioML I/Q
samples are more complex than ideal synthetic constellations, motivating the use
of data-driven models such as CNNs in later stages.

The raw dictionary has been converted into a processed `.npz` dataset with
arrays `x`, `y`, `snr`, and `classes`. The processed dataset is balanced across
modulation classes and SNR values, which provides a clean basis for later model
training and accuracy-by-SNR evaluation.
