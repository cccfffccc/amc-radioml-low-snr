# 实验日志 / Experiment Log

## 记录规范 / Logging Rules

每个有意义的实验都应该记录：

- Experiment ID：实验编号
- Question：实验要回答的问题
- Setup：数据、类别、模型、随机种子等设置
- Result：关键结果
- Conclusion：实验结论和下一步方向

实验日志不是流水账，而是为了保证项目可以复现、可以解释、可以写进报告。

## Template

### Experiment ID

Example: `E001_synthetic_nearest_centroid`

### Question

What question does this experiment answer?

### Setup

- Dataset:
- Classes:
- SNR range:
- Model or method:
- Random seed:

### Result

- Overall accuracy:
- Accuracy by SNR:
- Important confusion pairs:

### Conclusion

What did you learn? What should be tried next?

---

## E001_synthetic_nearest_centroid

### Question

Can simple handcrafted statistical features separate synthetic BPSK, QPSK, and
16QAM signals under different SNR conditions?

中文问题：

```text
简单手工统计特征能否区分不同 SNR 条件下的 BPSK、QPSK 和 16QAM 合成信号？
```

### Setup

- Dataset: synthetic I/Q dataset
- Classes: BPSK, QPSK, 16QAM
- SNR range: -4, 0, 4, 8, 12, 16 dB
- Samples per example: 128 complex I/Q samples
- Examples per class per SNR: 300
- Feature type: handcrafted statistical features
- Model or method: nearest-centroid classifier
- Train/test split: 80% / 20%
- Random seed: 42

### Feature Description

The baseline extracts 9 statistical features from each I/Q sequence:

- amplitude mean
- amplitude standard deviation
- amplitude maximum
- I-component mean
- I-component standard deviation
- Q-component mean
- Q-component standard deviation
- mean cos(phase)
- mean sin(phase)

这些特征主要描述信号的整体统计性质，但不能完整表达星座图的几何结构。

### Result

- Overall accuracy: 0.6861
- Overall accuracy in percentage: 68.61%

Accuracy by SNR:

| SNR (dB) | Accuracy |
|---:|---:|
| -4 | 0.4907 |
| 0 | 0.6000 |
| 4 | 0.8514 |
| 8 | 0.7696 |
| 12 | 0.6845 |
| 16 | 0.7017 |

Confusion matrix:

```text
Rows=true, columns=predicted
          BPSK    QPSK   16QAM
  BPSK     318       0      34
  QPSK       0     234     141
 16QAM       0     164     189
```

Generated figures:

- `reports/figures/synthetic_constellations_snr12.png`
- `reports/figures/synthetic_qpsk_waveform_snr8.png`
- `reports/figures/synthetic_snr_effect_constellations.png`

### Analysis

The baseline achieves 68.61% overall accuracy, which is clearly above random
guessing for a three-class problem. This indicates that simple statistical
features can capture part of the modulation structure.

From the confusion matrix, BPSK is separated relatively well. However, QPSK and
16QAM are frequently confused with each other. This is reasonable because the
current features summarize each signal using global statistics, while the key
difference between QPSK and 16QAM lies in detailed constellation geometry, such
as cluster number, cluster spacing, and grid-like structure.

The SNR visualization further shows that constellation points become more
concentrated as SNR increases and more scattered as SNR decreases. Therefore,
classification becomes more difficult in low-SNR conditions.

### Conclusion

This experiment establishes the first reproducible baseline for the AMC project.
The result shows that handcrafted statistical features are useful but limited.
They can capture coarse distributional differences, but they do not fully model
the geometric structure of I/Q constellations.

Next step:

```text
Stage 2 should compare stronger traditional machine learning baselines, such as
KNN, SVM, and Random Forest, using the same synthetic dataset and evaluation
protocol.
```

中文结论：

```text
本实验建立了自动调制识别项目的第一个可复现 baseline。简单统计特征能够捕捉部分调制差异，但不足以稳定区分 QPSK 和 16QAM。后续应引入更强的传统机器学习方法，并继续按 SNR 和混淆矩阵进行评估。
```

---

## E002_synthetic_traditional_ml_comparison

### Question

Using the same handcrafted features from Stage 1, how much can traditional
machine learning classifiers improve AMC performance compared with the
nearest-centroid baseline?

中文问题：

```text
在使用同一组手工统计特征的情况下，传统机器学习分类器相比最近质心 baseline 能提升多少？
```

### Setup

- Dataset: synthetic I/Q dataset
- Classes: BPSK, QPSK, 16QAM
- SNR range: -4, 0, 4, 8, 12, 16 dB
- Samples per example: 128 complex I/Q samples
- Feature type: 9 handcrafted statistical features
- Feature preprocessing: standardization using training-set mean and std
- Models:
  - Nearest Centroid
  - KNN k=5
  - Gaussian Naive Bayes
- Train/test split: 80% / 20%
- Random seed: 42

### Result

Overall accuracy:

| Model | Overall Accuracy |
|---|---:|
| Nearest Centroid | 0.6861 |
| KNN k=5 | 0.8194 |
| Gaussian NB | 0.7417 |

Accuracy by SNR:

| SNR (dB) | Nearest Centroid | KNN k=5 | Gaussian NB |
|---:|---:|---:|---:|
| -4 | 0.4907 | 0.6025 | 0.3913 |
| 0 | 0.6000 | 0.6324 | 0.5297 |
| 4 | 0.8514 | 0.7429 | 0.6286 |
| 8 | 0.7696 | 0.9267 | 0.9843 |
| 12 | 0.6845 | 0.9840 | 0.9679 |
| 16 | 0.7017 | 0.9945 | 0.8895 |

Best model:

```text
KNN k=5, overall accuracy = 0.8194
```

KNN confusion matrix:

```text
Rows=true, columns=predicted
          BPSK    QPSK   16QAM
  BPSK     345       4       3
  QPSK       9     283      83
 16QAM       4      92     257
```

Generated files:

- `experiments/stage2_traditional_ml_results.csv`
- `reports/figures/traditional_ml_accuracy_by_snr.png`
- `reports/figures/traditional_ml_confusion_matrix_knn_k5.png`

### Analysis

KNN k=5 improves the overall accuracy from 68.61% to 81.94%, showing that a more
flexible classifier can make better use of the same handcrafted features.
Compared with nearest-centroid, KNN does not force each class to be represented
by a single global center, so it can better adapt to local feature distributions.

The accuracy-by-SNR curve shows that KNN performance generally improves as SNR
increases. This matches the Stage 1 constellation observation: higher SNR leads
to clearer symbol clusters and easier classification.

The KNN confusion matrix shows that BPSK is classified very well, while the main
remaining confusion is between QPSK and 16QAM. This suggests that handcrafted
global features still cannot fully describe detailed constellation geometry.

### Conclusion

Stage 2 establishes stronger traditional machine learning baselines. KNN k=5 is
currently the best traditional method on the synthetic dataset, reaching 81.94%
overall accuracy. However, QPSK and 16QAM remain difficult to separate, which
motivates the next stage: using richer models and eventually learning directly
from raw I/Q data.

中文结论：

```text
传统机器学习方法相比最近质心 baseline 有明显提升，其中 KNN k=5 的整体准确率达到 81.94%。不过，QPSK 和 16QAM 仍然存在明显混淆，说明手工统计特征仍不足以完整刻画星座图几何结构。后续应接入更真实的数据集，并进一步使用 CNN 等模型直接从 I/Q 数据中学习特征。
```

---

## E003_knn_k_sweep

### Question

How does the KNN hyperparameter `k` affect AMC performance on the synthetic I/Q
dataset?

中文问题：

```text
KNN 中的 k 值会如何影响合成 I/Q 数据集上的自动调制识别性能？
```

### Setup

- Dataset: synthetic I/Q dataset
- Classes: BPSK, QPSK, 16QAM
- SNR range: -4, 0, 4, 8, 12, 16 dB
- Feature type: 9 handcrafted statistical features
- Feature preprocessing: standardization using training-set mean and std
- Model: KNN
- Tested k values: 1, 3, 5, 7, 11, 15, 21
- Train/test split: 80% / 20%
- Random seed: 42

### Result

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

Best setting:

```text
k = 15, overall accuracy = 0.8435
```

Accuracy by SNR:

| SNR (dB) | k=1 | k=3 | k=5 | k=7 | k=11 | k=15 | k=21 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -4 | 0.6087 | 0.6335 | 0.6025 | 0.6708 | 0.6584 | 0.6460 | 0.6149 |
| 0 | 0.6216 | 0.6703 | 0.6324 | 0.6703 | 0.6324 | 0.6595 | 0.6378 |
| 4 | 0.7086 | 0.7429 | 0.7429 | 0.7657 | 0.8057 | 0.8286 | 0.7600 |
| 8 | 0.8901 | 0.9215 | 0.9267 | 0.9110 | 0.9215 | 0.9058 | 0.9058 |
| 12 | 0.9893 | 0.9786 | 0.9840 | 0.9893 | 0.9893 | 1.0000 | 1.0000 |
| 16 | 0.9834 | 0.9945 | 0.9945 | 0.9945 | 0.9945 | 0.9945 | 0.9945 |

Generated files:

- `experiments/stage2_knn_k_sweep_results.csv`
- `reports/figures/knn_k_sweep_overall_accuracy.png`
- `reports/figures/knn_k_sweep_accuracy_by_snr.png`

### Analysis

The choice of `k` affects the trade-off between local sensitivity and smoothing.
Small `k` values depend strongly on very local neighbors, which can make the
model sensitive to noisy or atypical samples. Moderate `k` values aggregate more
neighbors and usually produce more stable predictions.

In this experiment, `k=15` achieves the best overall accuracy of 84.35%. The
performance drops when `k` increases to 21, suggesting that too much smoothing
can weaken local class boundaries.

The accuracy-by-SNR curves show that different `k` values behave similarly at
high SNR, where constellation structures are already clear. Differences are more
visible in low and medium SNR conditions, where noise makes local neighbor
relationships less stable.

### Conclusion

KNN performance is sensitive to the choice of `k`, but the effect is moderate on
this synthetic dataset. A moderate value such as `k=15` gives the best overall
result in the current experiment. This experiment also demonstrates the basic
workflow of hyperparameter tuning: vary one parameter, keep the dataset and
evaluation protocol fixed, and compare results using both overall accuracy and
accuracy by SNR.

中文结论：

```text
KNN 的 k 值会影响模型在局部敏感性和平滑性之间的平衡。较小的 k 更依赖局部邻居，容易受到噪声样本影响；适中的 k 能综合更多邻居信息，预测更稳定；过大的 k 可能过度平滑类别边界。本实验中 k=15 的整体准确率最高，为 84.35%。
```

---

## E004_radioml2016_10a_inspection

### Question

What is the structure of the RadioML 2016.10A dataset, including modulation
classes, SNR values, sample shapes, and total number of examples?

中文问题：

```text
RadioML 2016.10A 数据集的结构是什么？包括调制类别、SNR 范围、样本形状和样本总数。
```

### Setup

- Dataset: RadioML 2016.10A
- Raw data path: `data/raw/radioml2016_10a/RML2016.10a_dict.pkl`
- Inspection script: `scripts/07_inspect_radioml.py`
- Visualization script: `scripts/08_visualize_radioml_examples.py`

### Result

RadioML 2016.10A inspection summary:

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

Each `(modulation, snr)` pair contains:

```text
1000 examples, shape = (1000, 2, 128), dtype = float32
```

Generated files:

- `experiments/radioml2016_10a_summary.json`
- `experiments/radioml2016_10a_key_summary.csv`
- `reports/figures/radioml2016_10a_example_constellations.png`

### Analysis

The dataset is organized as a dictionary whose keys are `(modulation, snr)` and
whose values are arrays of I/Q examples. Compared with the synthetic dataset
used in Stage 1 and Stage 2, RadioML 2016.10A is much larger and more complex:
it contains 11 modulation classes and SNR values from -20 dB to 18 dB.

The initial I/Q visualization shows that RadioML samples do not always resemble
ideal textbook constellations. This is expected because each example is a short
I/Q time sequence affected by signal processing and channel conditions. Low-SNR
samples are especially difficult to interpret visually.

### Conclusion

RadioML 2016.10A has been successfully integrated into the project. The dataset
structure has been verified, summary files have been generated, and initial I/Q
visualizations have been created. The next step is to convert the raw dictionary
into a clean processed format suitable for model training and evaluation.

中文结论：

```text
RadioML 2016.10A 数据集已经成功接入项目。数据集包含 11 类调制方式、20 个 SNR 条件和 220000 个样本。每个样本形状为 (2, 128)。初步可视化表明，RadioML 样本比前面合成数据更复杂，不一定呈现理想星座图结构，因此后续需要使用 CNN 等模型直接从原始 I/Q 序列中学习特征。
```

---

## E005_radioml2016_10a_processed_dataset

### Question

Can the raw RadioML 2016.10A dictionary be converted into a clean processed
dataset format for model training and evaluation?

中文问题：

```text
能否将 RadioML 2016.10A 原始 dictionary 转换成适合后续模型训练和评估的统一 processed dataset？
```

### Setup

- Raw dataset: `data/raw/radioml2016_10a/RML2016.10a_dict.pkl`
- Conversion script: `scripts/09_prepare_radioml_dataset.py`
- Check script: `scripts/10_check_processed_radioml.py`
- Output dataset: `data/processed/radioml2016_10a/radioml2016_10a_dataset.npz`
- Label mapping: `data/processed/radioml2016_10a/label_mapping.json`
- Random seed for shuffling: 42

### Result

Processed dataset:

```text
x shape: (220000, 2, 128), dtype=float32
y shape: (220000,), dtype=int64
snr shape: (220000,), dtype=int64
compressed file size: 199.05 MB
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

Class balance:

```text
Each class has 20000 examples.
```

SNR balance:

```text
Each SNR value has 11000 examples.
```

### Analysis

The processed dataset stores all I/Q samples in a single array `x`, with labels
stored in `y` and SNR values stored in `snr`. This format is easier to use for
machine learning pipelines than the original dictionary indexed by
`(modulation, snr)`.

The dataset is balanced across classes and SNR levels, which means overall
accuracy will not be dominated by a majority class. The separate `snr` array
also makes it straightforward to compute accuracy-by-SNR in later experiments.

### Conclusion

The RadioML 2016.10A dataset has been converted into a clean processed format.
The project is now ready to build train/validation/test splits and prepare
models for RadioML-based AMC experiments.

中文结论：

```text
RadioML 2016.10A 已经成功转换为统一 processed dataset。数据包含 x、y、snr 和 classes，类别与 SNR 分布均衡，适合后续构建训练集、验证集、测试集，并进行 CNN baseline 和 accuracy-by-SNR 评估。
```

---

## E006_radioml2016_10a_stratified_splits

### Question

Can the processed RadioML 2016.10A dataset be split into train, validation, and
test sets while preserving class and SNR balance?

中文问题：

```text
能否在保持调制类别和 SNR 分布平衡的前提下，将 RadioML 2016.10A processed dataset 划分为训练集、验证集和测试集？
```

### Setup

- Dataset: `data/processed/radioml2016_10a/radioml2016_10a_dataset.npz`
- Split script: `scripts/11_create_radioml_splits.py`
- Check script: `scripts/12_check_radioml_splits.py`
- Split strategy: stratified by `(class, SNR)`
- Split ratio: 70% train, 15% validation, 15% test
- Random seed: 42

### Result

Generated files:

- `data/processed/radioml2016_10a/splits_seed42.npz`
- `data/processed/radioml2016_10a/splits_seed42_summary.json`

Split sizes:

| Split | Size |
|---|---:|
| Train | 154000 |
| Validation | 33000 |
| Test | 33000 |

Coverage check:

```text
Total split indices: 220000
Unique split indices: 220000
Dataset size: 220000
```

Class balance:

```text
Train: 14000 examples per class
Val:    3000 examples per class
Test:   3000 examples per class
```

SNR balance:

```text
Train: 7700 examples per SNR
Val:   1650 examples per SNR
Test:  1650 examples per SNR
```

### Analysis

The split is stratified by both modulation class and SNR. This is important for
AMC because the model must be evaluated not only by overall accuracy but also by
accuracy at each SNR level. If low-SNR or high-SNR samples were unevenly
distributed across train/validation/test sets, the evaluation could become
misleading.

The coverage check confirms that every example appears exactly once across the
three splits. The class and SNR counts also show that the split preserves the
balanced structure of the original dataset.

### Conclusion

The RadioML 2016.10A processed dataset now has a fixed, reproducible, and
balanced train/validation/test split. This split is suitable for later CNN
baseline training, model selection on the validation set, and final reporting on
the test set.

中文结论：

```text
RadioML 2016.10A processed dataset 已经完成固定划分。划分按 (class, SNR) 分层进行，比例为 70/15/15，能够保证训练集、验证集和测试集在调制类别与 SNR 上保持平衡。该划分适合后续 CNN baseline 训练、验证集调参和测试集最终评估。
```

---

## E007_radioml2016_10a_traditional_baselines

### Question

How well do handcrafted statistical features and traditional classifiers perform
on the RadioML 2016.10A dataset?

中文问题：

```text
手工统计特征和传统分类器在 RadioML 2016.10A 数据集上的表现如何？
```

### Setup

- Dataset: `data/processed/radioml2016_10a/radioml2016_10a_dataset.npz`
- Split file: `data/processed/radioml2016_10a/splits_seed42.npz`
- Train size: 154000
- Test size: 33000
- Feature type: 9 handcrafted statistical features
- Feature preprocessing: standardization using training-set mean and std
- Models:
  - Nearest Centroid
  - Gaussian Naive Bayes
  - KNN k=15 subset
- KNN reference subset: 26400 examples, balanced by `(class, SNR)`

### Result

Overall accuracy:

| Model | Overall Accuracy |
|---|---:|
| Nearest Centroid | 0.2348 |
| Gaussian NB | 0.3224 |
| KNN k=15 subset | 0.3750 |

Best model:

```text
KNN k=15 subset, overall accuracy = 0.3750
```

Selected accuracy by SNR for KNN k=15 subset:

| SNR (dB) | Accuracy |
|---:|---:|
| -20 | 0.0970 |
| -10 | 0.1418 |
| 0 | 0.4091 |
| 6 | 0.6006 |
| 12 | 0.6370 |
| 18 | 0.6103 |

Generated files:

- `experiments/stage3_5_radioml_traditional_results.csv`
- `reports/figures/radioml_traditional_accuracy_by_snr.png`
- `reports/figures/radioml_traditional_confusion_matrix_knn_k15_subset.png`

### Analysis

Traditional baselines perform much worse on RadioML than on the earlier
synthetic dataset. This is expected because RadioML contains more modulation
classes, wider SNR conditions, and more realistic I/Q sequence characteristics.

The accuracy-by-SNR curve shows a clear trend: performance is close to random
guessing at very low SNR and improves as SNR increases. However, even the best
traditional baseline remains limited at high SNR, reaching only around 60% in
many high-SNR conditions.

The normalized confusion matrix shows that several classes remain difficult to
separate using simple global features, especially QAM-related classes and some
analog modulation classes. This suggests that handcrafted features are not
sufficient to represent detailed temporal and modulation-specific structures in
RadioML.

### Conclusion

Stage 3.5 provides a necessary non-deep-learning reference point on RadioML
2016.10A. The best traditional method reaches 37.50% overall accuracy, which is
clearly limited. This result motivates Stage 4: training CNN baselines directly
on raw I/Q sequences and evaluating whether learned representations improve
overall accuracy and low-SNR robustness.

中文结论：

```text
RadioML 2016.10A 上的传统 ML baseline 表现明显低于合成数据。最佳传统方法为 KNN k=15 subset，整体准确率 37.50%。accuracy-by-SNR 曲线表明模型性能随 SNR 增大而提升，但高 SNR 下仍然有限。这说明手工统计特征不足以表达 RadioML 中复杂的 I/Q 时序结构，后续有必要训练 CNN baseline。
```

---

## E008_radioml2016_10a_cnn_baseline_quick

### Question

Can a lightweight CNN trained directly on raw I/Q sequences outperform the
traditional handcrafted-feature baselines on RadioML 2016.10A?

中文问题：

```text
直接输入原始 I/Q 序列的轻量 CNN，能否超过 RadioML 上的传统手工特征 baseline？
```

### Setup

- Dataset: RadioML 2016.10A processed dataset
- Input shape: `(2, 128)`
- Split: `splits_seed42.npz`
- Model: lightweight 1D CNN
- Device: CPU
- Epochs: 3
- Batch size: 256
- Optimizer: Adam
- Learning rate: 1e-3
- Train subset: 44000 examples, balanced by `(class, SNR)`
- Validation subset: 12000 examples
- Test set: 33000 examples
- Run name: `cnn_baseline_quick`

### Result

Training history:

| Epoch | Train Acc | Val Acc |
|---:|---:|---:|
| 1 | 0.3925 | 0.1769 |
| 2 | 0.4927 | 0.3235 |
| 3 | 0.5098 | 0.4892 |

Final result:

```text
Best validation accuracy: 0.4892
Test accuracy: 0.4936
```

Comparison:

| Method | Test Accuracy |
|---|---:|
| Best traditional baseline: KNN k=15 subset | 0.3750 |
| CNN baseline quick | 0.4936 |

Selected accuracy by SNR:

| SNR (dB) | Accuracy |
|---:|---:|
| -20 | 0.0945 |
| -10 | 0.2945 |
| 0 | 0.6309 |
| 6 | 0.7248 |
| 12 | 0.7261 |
| 18 | 0.7333 |

Generated files:

- `models/cnn_baseline_quick.pt`
- `experiments/cnn_baseline_quick_history.csv`
- `experiments/cnn_baseline_quick_metrics.json`
- `reports/figures/cnn_baseline_quick_training_history.png`
- `reports/figures/cnn_baseline_quick_accuracy_by_snr.png`
- `reports/figures/cnn_baseline_quick_confusion_matrix.png`

### Analysis

The CNN quick baseline clearly outperforms the best traditional baseline,
improving test accuracy from 37.50% to 49.36%. This supports the hypothesis that
learned representations from raw I/Q sequences are more effective than a small
set of handcrafted global statistics.

The accuracy-by-SNR curve shows that the CNN still struggles at very low SNR,
where performance is close to random guessing. However, accuracy improves
rapidly as SNR increases and reaches around 73% at high SNR.

The training curve shows that validation accuracy is still increasing after 3
epochs, so this quick baseline is not fully optimized. It is sufficient as a
first CNN reference point, but later experiments can train longer or use a
stronger model.

### Conclusion

Stage 4 establishes the first CNN baseline on RadioML 2016.10A. Even a
lightweight CPU-trained CNN outperforms traditional handcrafted-feature
baselines. The remaining weakness at low SNR provides a clear motivation for
the later low-SNR robustness improvement stage.

中文结论：

```text
Stage 4 已经建立第一个 RadioML CNN baseline。该模型直接输入原始 I/Q 序列，在 quick setting 下测试准确率达到 49.36%，明显超过传统 baseline 的 37.50%。不过低 SNR 下仍然接近随机猜测，说明后续低信噪比鲁棒性改进具有明确意义。
```

---

## E009_low_snr_weighting_and_augmentation_attempt

### Question

Can low-SNR weighted training and signal-domain I/Q augmentation improve
low-SNR robustness compared with the CNN quick baseline?

中文问题：

```text
低 SNR 加权训练和信号域 I/Q 数据增强能否提升 CNN quick baseline 的低信噪比鲁棒性？
```

### Setup

- Baseline: `cnn_baseline_quick`
- Improved attempt 1: `cnn_low_snr_aug_quick`
- Improved attempt 2: `cnn_low_snr_weighted_quick`
- Dataset: RadioML 2016.10A processed dataset
- Model: same lightweight 1D CNN architecture
- Epochs: 3
- Train subset size: 44000
- Validation subset size: 12000
- Test size: 33000
- Low-SNR weighting:
  - `SNR <= -6 dB`: weight 2.0
  - `-6 dB < SNR <= 2 dB`: weight 1.3
  - `SNR > 2 dB`: weight 1.0
- Augmentations for attempt 1:
  - phase rotation
  - amplitude scaling
  - time shift
  - light noise

### Result

| Run | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN baseline quick | 0.4936 | 0.2145 | 0.5876 | 0.7256 |
| Low-SNR weighted + aug | 0.4597 | 0.1680 | 0.5741 | 0.6942 |
| Low-SNR weighted only | 0.4882 | 0.2096 | 0.5911 | 0.7155 |

Generated files:

- `models/cnn_low_snr_aug_quick.pt`
- `models/cnn_low_snr_weighted_quick.pt`
- `experiments/cnn_low_snr_aug_quick_metrics.json`
- `experiments/cnn_low_snr_weighted_quick_metrics.json`
- `reports/figures/cnn_variant_comparison_accuracy_by_snr.png`

### Analysis

The first low-SNR improvement attempt did not outperform the CNN quick baseline.
The weighted + augmented version reduced overall accuracy and also reduced
low-SNR accuracy. The weighted-only version was closer to the baseline and
slightly improved the mid-SNR range from -4 dB to 2 dB, but it still reduced
overall and low-SNR accuracy.

This suggests that broad signal-domain augmentation may be too aggressive for
the current quick training setup. It also suggests that extremely low-SNR
examples may contain too little class-discriminative information for simple
loss weighting to help.

### Conclusion

This attempt should not be used as the final improvement. It is still a useful
ablation because it shows that low-SNR robustness is nontrivial and that naive
weighting or broad augmentation can hurt performance.

中文结论：

```text
第一次低 SNR 改进尝试没有成功。低 SNR 加权 + 信号域增强使整体准确率和极低 SNR 准确率下降；仅加权版本接近 baseline，但仍未超过 baseline。该结果说明低 SNR 鲁棒性不能靠简单加权或较强增强直接解决，后续需要更温和、更有针对性的策略。
```

---

## E010_radioml2016_10a_cnn_baseline_stronger

### Question

Does training the CNN baseline longer with a larger balanced training subset
improve RadioML classification performance, especially across SNR levels?

中文问题：

```text
使用更大的平衡训练子集和更多 epoch 训练 CNN baseline，能否提升 RadioML 分类性能，尤其是不同 SNR 区间的表现？
```

### Setup

- Dataset: RadioML 2016.10A processed dataset
- Model: same lightweight 1D CNN as `cnn_baseline_quick`
- Device: CPU
- Epochs: 8
- Batch size: 256
- Learning rate: 1e-3
- Train subset: 66000 examples, balanced by `(class, SNR)`
- Validation subset: 16000 examples
- Test set: 33000 examples
- Run name: `cnn_baseline_stronger`

### Result

Final result:

```text
Best validation accuracy: 0.5133
Test accuracy: 0.5169
```

Comparison with quick baseline:

| Run | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN baseline quick | 0.4936 | 0.2145 | 0.5876 | 0.7256 |
| CNN baseline stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |

Selected accuracy by SNR:

| SNR (dB) | Accuracy |
|---:|---:|
| -20 | 0.0939 |
| -10 | 0.1945 |
| -6 | 0.4509 |
| 0 | 0.7133 |
| 6 | 0.7933 |
| 14 | 0.8024 |
| 18 | 0.7812 |

Generated files:

- `models/cnn_baseline_stronger.pt`
- `experiments/cnn_baseline_stronger_history.csv`
- `experiments/cnn_baseline_stronger_metrics.json`
- `reports/figures/cnn_baseline_stronger_training_history.png`
- `reports/figures/cnn_baseline_stronger_accuracy_by_snr.png`
- `reports/figures/cnn_baseline_stronger_confusion_matrix.png`

### Analysis

The stronger CNN baseline improves overall accuracy from 49.36% to 51.69%.
The improvement mainly comes from mid-SNR and high-SNR regions. High-SNR
accuracy increases from 72.56% to 78.49%, and mid-SNR accuracy increases from
58.76% to 64.53%.

However, low-SNR accuracy decreases from 21.45% to 18.48%. This indicates that
improving overall training strength does not automatically improve low-SNR
robustness. Very low-SNR samples remain close to random guessing.

### Conclusion

The stronger CNN baseline should become the new main CNN reference for overall
performance, but the quick baseline remains informative for low-SNR comparison.
Future low-SNR improvement strategies should explicitly optimize low-SNR or
grouped-SNR metrics rather than relying on overall accuracy alone.

中文结论：

```text
更强 CNN baseline 将整体测试准确率从 49.36% 提升到 51.69%，主要提升来自中高 SNR 区间。但极低 SNR 表现没有提升，反而下降。这说明提高训练强度不能自动解决低 SNR 鲁棒性问题，后续需要设计更明确的低 SNR 优化策略。
```

---

## E011_snr_curriculum_learning_attempt

### Question

Can an SNR-based curriculum learning schedule improve low-SNR robustness
compared with the stronger CNN baseline?

中文问题：

```text
基于 SNR 的课程学习策略能否相比 stronger CNN baseline 提升低信噪比鲁棒性？
```

### Setup

- Dataset: RadioML 2016.10A processed dataset
- Model: same lightweight 1D CNN architecture
- Device: CPU
- Batch size: 256
- Learning rate: 1e-3
- Max train examples per `(class, SNR)` group: 300
- Validation subset: 16000 examples
- Test set: 33000 examples
- Run name: `cnn_curriculum_snr`

Curriculum schedule:

| Stage | SNR Range | Epochs | Train Size |
|---|---|---:|---:|
| Stage 1 | SNR >= 0 dB | 2 | 33000 |
| Stage 2 | SNR >= -6 dB | 3 | 42900 |
| Stage 3 | all SNR | 3 | 66000 |

### Result

Final result:

```text
Best validation accuracy: 0.4718
Test accuracy: 0.4670
```

Comparison:

| Run | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN baseline stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |
| CNN curriculum SNR | 0.4670 | 0.1167 | 0.6324 | 0.7346 |

Generated files:

- `models/cnn_curriculum_snr.pt`
- `experiments/cnn_curriculum_snr_history.csv`
- `experiments/cnn_curriculum_snr_metrics.json`
- `reports/figures/cnn_curriculum_snr_training_history.png`
- `reports/figures/cnn_curriculum_snr_accuracy_by_snr.png`
- `reports/figures/cnn_curriculum_snr_confusion_matrix.png`

### Analysis

The curriculum schedule did not improve robustness. It reduced overall accuracy
and low-SNR accuracy compared with the stronger CNN baseline. The model performs
reasonably in medium and high SNR regions, but very low-SNR performance is close
to random guessing.

The training history suggests a distribution shift between stages. The model
first learns from clearer signals, but the final all-SNR stage is not sufficient
to adapt to very noisy examples. This may cause the model to remain biased
toward clearer signal structures.

### Conclusion

This curriculum attempt is a negative result. It should be reported as an
ablation, not as a successful improvement. A better low-SNR strategy should be
more carefully designed, possibly using grouped-SNR validation selection,
gentler augmentation, longer all-SNR fine-tuning, or a stronger architecture.

中文结论：

```text
本次 SNR curriculum learning 尝试没有成功。相比 stronger CNN baseline，overall accuracy 和 low-SNR accuracy 均下降。结果说明，简单地先训练高 SNR 再加入低 SNR，并不能保证低 SNR 鲁棒性提升，后续需要更精细的策略。
```

---

## E012_snr_aware_model_selection

### Question

Across all CNN variants, which model is best under different SNR-aware
evaluation metrics?

中文问题：

```text
在所有 CNN 变体中，不同 SNR 分组指标下哪个模型表现最好？
```

### Setup

- Input metrics:
  - `cnn_baseline_quick_metrics.json`
  - `cnn_baseline_stronger_metrics.json`
  - `cnn_low_snr_aug_quick_metrics.json`
  - `cnn_low_snr_weighted_quick_metrics.json`
  - `cnn_curriculum_snr_metrics.json`
- Summary script: `scripts/18_snr_aware_model_selection.py`
- Metrics:
  - overall accuracy
  - very low SNR `<= -12 dB`
  - low SNR `<= -6 dB`
  - mid SNR `-4..2 dB`
  - high SNR `>= 4 dB`
  - specific SNR values: 0 dB and 18 dB

### Result

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| CNN stronger | 0.5169 | 0.1005 | 0.1848 | 0.6453 | 0.7849 |
| Low-SNR weighted + aug | 0.4597 | 0.1030 | 0.1680 | 0.5741 | 0.6942 |
| Low-SNR weighted | 0.4882 | 0.1245 | 0.2096 | 0.5911 | 0.7155 |
| SNR curriculum | 0.4670 | 0.0909 | 0.1167 | 0.6324 | 0.7346 |

Best models:

| Metric | Best Model | Value |
|---|---|---:|
| Overall | CNN stronger | 0.5169 |
| Very low SNR <= -12 | CNN quick | 0.1279 |
| Low SNR <= -6 | CNN quick | 0.2145 |
| Mid SNR -4..2 | CNN stronger | 0.6453 |
| High SNR >= 4 | CNN stronger | 0.7849 |

Generated files:

- `experiments/snr_aware_model_selection.csv`
- `experiments/snr_aware_model_selection.json`
- `reports/figures/snr_aware_model_selection_grouped_metrics.png`

### Analysis

The stronger CNN baseline is the best overall model and is clearly strongest in
mid-SNR and high-SNR regions. However, the quick CNN baseline has slightly
better very-low and low-SNR grouped scores. This does not mean the quick model
solves low-SNR AMC, because the absolute low-SNR accuracy remains low and close
to random guessing in the very low SNR region.

The attempted low-SNR weighting, signal augmentation, and curriculum learning
strategies did not outperform the baselines under grouped SNR evaluation.

### Conclusion

SNR-aware model selection provides a more honest conclusion than claiming a
failed improvement as successful. The project can report that CNNs outperform
traditional handcrafted-feature methods, but that robust very-low-SNR AMC
remains unresolved under the current attempted strategies.

中文结论：

```text
SNR-aware evaluation 显示，stronger CNN 是 overall、mid-SNR 和 high-SNR 下最好的模型；quick CNN 在 very-low/low SNR 分组下略高，但绝对准确率仍然很低。低 SNR 加权、增强和 curriculum learning 均未真正解决低 SNR 鲁棒性问题。因此，本项目应诚实报告 trade-off，而不是强行宣称失败改进有效。
```

---

## E013_rescnn_structural_improvement

### Question

Can a residual 1D CNN improve RadioML 2016.10A modulation classification over
the previous stronger CNN baseline?

中文问题：

```text
在相同数据划分和相近训练规模下，残差 1D CNN 能否比 stronger CNN baseline 获得更好的总体性能和中高 SNR 性能？
```

### Setup

- Script: `scripts/19_train_rescnn_baseline.py`
- Run name: `rescnn_baseline`
- Dataset: RadioML 2016.10A processed dataset
- Split: fixed stratified train/validation/test split, seed 42
- Training subset: 66000 examples, balanced by `(class, SNR)`
- Validation subset: 16000 examples
- Test set: 33000 examples
- Epochs: 8
- Batch size: 256
- Learning rate: 0.001
- Device: CPU

Model design:

```text
Conv1d stem -> residual blocks -> 128-channel residual stage
-> adaptive average pooling -> dropout -> linear classifier
```

### Result

| Model | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |

Detailed ResCNN result:

```text
best validation accuracy = 0.5345
test accuracy = 0.5310
low SNR <= -6 dB = 0.1871
mid SNR -4..2 dB = 0.6882
high SNR >= 4 dB = 0.7964
```

Generated files:

- `models/rescnn_baseline.pt`
- `experiments/rescnn_baseline_history.csv`
- `experiments/rescnn_baseline_metrics.json`
- `reports/figures/rescnn_baseline_training_history.png`
- `reports/figures/rescnn_baseline_accuracy_by_snr.png`
- `reports/figures/rescnn_baseline_confusion_matrix.png`

### Analysis

The residual CNN provides a modest but meaningful structural improvement. The
main gain is in the mid-SNR transition region, where accuracy increases from
0.6453 to 0.6882. High-SNR accuracy also improves slightly, and overall test
accuracy rises from 0.5169 to 0.5310.

The low-SNR score does not meaningfully improve. This confirms that increasing
model capacity and trainability helps capture clearer signal structures, but it
does not automatically solve very noisy modulation recognition.

### Conclusion

ResCNN is the current best main model for this project. It can be reported as a
successful structural improvement over the CNN baseline, while low-SNR
robustness should still be treated as an open challenge.

中文结论：

```text
ResCNN 是目前最强的主模型。它在 overall、mid-SNR 和 high-SNR 上超过 stronger CNN baseline，说明残差结构带来了有效的结构性改进。但它没有真正解决极低 SNR 的识别问题，因此最终报告中应同时强调“结构改进有效”和“低 SNR 鲁棒性仍未解决”。
```

---

## E014_snr_aware_model_selection_with_rescnn

### Question

After adding ResCNN, which model is best under each SNR-aware evaluation
metric?

中文问题：

```text
加入 ResCNN 后，不同 SNR 分组指标下哪个模型最优？
```

### Setup

- Script: `scripts/18_snr_aware_model_selection.py`
- Added run: `rescnn_baseline`
- Outputs:
  - `experiments/snr_aware_model_selection.csv`
  - `experiments/snr_aware_model_selection.json`
  - `reports/figures/snr_aware_model_selection_grouped_metrics.png`

### Result

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| CNN stronger | 0.5169 | 0.1005 | 0.1848 | 0.6453 | 0.7849 |
| Low-SNR weighted + aug | 0.4597 | 0.1030 | 0.1680 | 0.5741 | 0.6942 |
| Low-SNR weighted | 0.4882 | 0.1245 | 0.2096 | 0.5911 | 0.7155 |
| SNR curriculum | 0.4670 | 0.0909 | 0.1167 | 0.6324 | 0.7346 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |

Best models:

| Metric | Best Model | Value |
|---|---|---:|
| Overall | ResCNN baseline | 0.5310 |
| Very low SNR <= -12 | CNN quick | 0.1279 |
| Low SNR <= -6 | CNN quick | 0.2145 |
| Mid SNR -4..2 | ResCNN baseline | 0.6882 |
| High SNR >= 4 | ResCNN baseline | 0.7964 |
| SNR = 0 dB | ResCNN baseline | 0.7406 |
| SNR = 18 dB | ResCNN baseline | 0.7909 |

### Conclusion

The final model-selection conclusion changes after adding ResCNN: ResCNN is the
best overall, mid-SNR, and high-SNR model. CNN quick remains best under the
very-low/low-SNR grouped metrics, but the absolute low-SNR accuracy is still
low. Therefore, the project should use ResCNN as the main model and discuss
low-SNR robustness as a limitation and future direction.

---

## E015_literature_guided_snr_hard_routing

### Question

Can a simple SNR-aware routing strategy, inspired by mixture-of-experts AMC,
combine the low-SNR advantage of CNN quick and the mid/high-SNR advantage of
ResCNN?

中文问题：

```text
参考 MoE-AMC 的“低 SNR / 高 SNR 分治”思想，能否通过 SNR 硬路由把 quick CNN 和 ResCNN 的优势结合起来？
```

### Setup

- Script: `scripts/20_snr_hard_routing_ensemble.py`
- Run name: `snr_hard_routing_quick_rescnn`
- Low-SNR expert: `cnn_baseline_quick`
- High-SNR expert: `rescnn_baseline`
- Threshold selection: validation overall accuracy
- Selected threshold: `SNR <= -8 dB` uses quick CNN; higher SNR uses ResCNN
- No additional model training required

### Result

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |

Generated files:

- `experiments/snr_hard_routing_quick_rescnn_metrics.json`
- `reports/figures/snr_hard_routing_quick_rescnn_accuracy_by_snr.png`
- `reports/figures/snr_hard_routing_quick_rescnn_confusion_matrix.png`

### Analysis

SNR hard routing improves overall accuracy from 0.5310 to 0.5416. The method
works because it uses quick CNN in the lower-SNR region, where quick CNN is
slightly stronger, and ResCNN in the mid/high-SNR region, where ResCNN is
clearly better.

This is not a full learned MoE, but it is a clean and reproducible
literature-inspired approximation. It also avoids test-set tuning because the
routing threshold is selected on the validation set.

### Conclusion

SNR hard routing is the current best overall method and is a credible project
innovation point.

中文结论：

```text
SNR 硬路由是目前最成功的文献启发方案。它将 overall accuracy 从 ResCNN 的 0.5310 提升到 0.5416，并且方法逻辑清晰、实现轻量、容易解释，适合作为最终项目的小创新点。
```

---

## E016_literature_guided_iq_ap_fusion

### Question

Can MLDNN-style multi-representation fusion improve AMC by combining raw I/Q
with amplitude-phase features?

中文问题：

```text
参考 MLDNN 的多表示融合思想，将原始 I/Q 与幅度/相位派生表示融合，能否提升 AMC 性能？
```

### Setup

- Script: `scripts/21_train_iq_ap_fusion.py`
- Run name: `iq_ap_fusion`
- I/Q branch: raw two-channel sequence
- A/P branch: amplitude, cos(phase), sin(phase)
- Training subset: 66000 examples, balanced by `(class, SNR)`
- Validation subset: 16000 examples
- Test set: 33000 examples
- Epochs: 6
- Batch size: 256
- Device: CPU

### Result

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |

Detailed result:

```text
best validation accuracy = 0.5293
test accuracy = 0.5308
low SNR <= -6 dB = 0.1695
mid SNR -4..2 dB = 0.7073
high SNR >= 4 dB = 0.8039
```

Generated files:

- `models/iq_ap_fusion.pt`
- `experiments/iq_ap_fusion_history.csv`
- `experiments/iq_ap_fusion_metrics.json`
- `reports/figures/iq_ap_fusion_training_history.png`
- `reports/figures/iq_ap_fusion_accuracy_by_snr.png`
- `reports/figures/iq_ap_fusion_confusion_matrix.png`

### Analysis

The fusion model does not improve overall accuracy over ResCNN because low-SNR
performance drops. However, it becomes the best model in mid-SNR and high-SNR
regions. This suggests that amplitude-phase information is useful when signal
structure is sufficiently visible, but it is fragile under severe noise.

### Conclusion

I/Q + A/P fusion is not the best overall model, but it is an important ablation.
It supports the claim that multi-representation information helps in mid/high
SNR, while very-low-SNR robustness requires a different strategy.

中文结论：

```text
I/Q + A/P fusion 没有成为 overall 最强模型，但它在 mid-SNR 和 high-SNR 下表现最好，说明幅相信息在信号结构较清晰时有帮助；低 SNR 下这类表示反而更容易被噪声破坏。
```

---

## E017_snr_aware_model_selection_with_literature_trials

### Question

After adding literature-guided SNR routing and I/Q + A/P fusion, which method
is best under each grouped metric?

### Setup

- Script: `scripts/18_snr_aware_model_selection.py`
- Added runs:
  - `snr_hard_routing_quick_rescnn`
  - `iq_ap_fusion`

### Result

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| CNN stronger | 0.5169 | 0.1005 | 0.1848 | 0.6453 | 0.7849 |
| Low-SNR weighted + aug | 0.4597 | 0.1030 | 0.1680 | 0.5741 | 0.6942 |
| Low-SNR weighted | 0.4882 | 0.1245 | 0.2096 | 0.5911 | 0.7155 |
| SNR curriculum | 0.4670 | 0.0909 | 0.1167 | 0.6324 | 0.7346 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |

Best models:

| Metric | Best Model | Value |
|---|---|---:|
| Overall | SNR hard routing | 0.5416 |
| Very low SNR <= -12 | CNN quick | 0.1279 |
| Low SNR <= -6 | CNN quick | 0.2145 |
| Mid SNR -4..2 | I/Q + A/P fusion | 0.7073 |
| High SNR >= 4 | I/Q + A/P fusion | 0.8039 |
| SNR = 0 dB | I/Q + A/P fusion | 0.7733 |
| SNR = 18 dB | I/Q + A/P fusion | 0.8121 |

### Conclusion

The best final story is now more nuanced:

```text
SNR hard routing is best overall. I/Q + A/P fusion is best in mid/high SNR.
CNN quick remains marginally best in very-low/low SNR, but absolute low-SNR
accuracy remains low. Therefore, literature-guided SNR-aware modeling improves
the system, while robust very-low-SNR AMC remains a limitation.
```

---

## E018_low_snr_shrinkage_multiscale_expert

### Question

Can a dedicated low-SNR expert improve low-SNR accuracy compared with CNN quick
while accepting that it will not be used for mid/high SNR?

中文问题：

```text
如果只针对 SNR <= -6 dB 训练一个低 SNR 专家，并加入残差收缩、多尺度卷积和 SE 注意力，能否超过原先低 SNR 最好的 quick CNN？
```

### Literature Motivation

This experiment combines ideas from:

- threshold/denoising methods such as TADCNN
- residual shrinkage methods such as DP-DRSN
- multi-scale and channel-attention methods such as SE-MSFN

### Setup

- Script: `scripts/22_train_low_snr_shrinkage_msnet.py`
- Run name: `low_snr_shrinkage_msnet`
- Training data: only `SNR <= -6 dB`
- Training subset: 44000 examples
- Validation subset: 13200 low-SNR examples
- Epochs: 8
- Batch size: 256
- Learning rate: 0.0008
- Augmentation: false

### Result

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| Low-SNR shrinkage expert | 0.2581 | 0.1375 | 0.2434 | 0.3209 | 0.2414 |

Generated files:

- `models/low_snr_shrinkage_msnet.pt`
- `experiments/low_snr_shrinkage_msnet_history.csv`
- `experiments/low_snr_shrinkage_msnet_metrics.json`
- `reports/figures/low_snr_shrinkage_msnet_training_history.png`
- `reports/figures/low_snr_shrinkage_msnet_accuracy_by_snr.png`
- `reports/figures/low_snr_shrinkage_msnet_confusion_matrix.png`

### Analysis

The low-SNR expert successfully improves low-SNR accuracy from 0.2145 to
0.2434. Its mid/high-SNR performance is poor, but this is expected because it
is trained as a specialist, not as an all-SNR classifier.

### Conclusion

This is the first successful low-SNR-focused model improvement in the project.
It should be used only through SNR-aware routing.

中文结论：

```text
低 SNR shrinkage expert 成功把 low-SNR accuracy 从 0.2145 提升到 0.2434。它不是通用模型，而是低 SNR 专家，因此必须通过 SNR 路由与中高 SNR 专家结合使用。
```

---

## E019_guarded_snr_moe_hybrid

### Question

Can we combine the low-SNR expert and the mid/high-SNR fusion expert to improve
low-SNR accuracy while preserving mid/high-SNR performance?

中文问题：

```text
能否用低 SNR shrinkage expert 负责低 SNR，用 I/Q + A/P fusion 负责中高 SNR，从而在提升低 SNR 的同时保住中高 SNR？
```

### Literature Motivation

This final method combines several literature directions:

- MoE-AMC / GAMC: SNR-aware routing
- TADCNN / DP-DRSN: threshold denoising and residual shrinkage
- SE-MSFN: multi-scale attention
- MLDNN: I/Q and amplitude-phase fusion

### Setup

- Script: `scripts/23_guarded_snr_moe.py`
- Run name: `guarded_snr_moe_shrinkage_iqap`
- Low expert: `low_snr_shrinkage_msnet`
- High expert: `iq_ap_fusion`
- Guard rule: maximize validation low-SNR accuracy while preserving mid/high-SNR accuracy
- Selected threshold: `SNR <= -6 dB` uses the low expert
- Test set: 33000 examples

### Result

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |
| Guarded SNR-MoE | 0.5604 | 0.1375 | 0.2434 | 0.7073 | 0.8039 |

Generated files:

- `experiments/guarded_snr_moe_shrinkage_iqap_metrics.json`
- `reports/figures/guarded_snr_moe_shrinkage_iqap_accuracy_by_snr.png`
- `reports/figures/guarded_snr_moe_shrinkage_iqap_confusion_matrix.png`
- `docs/16_guarded_snr_moe_hybrid.md`

### Analysis

Guarded SNR-MoE achieves the intended design goal:

```text
low-SNR accuracy improves: 0.2145 -> 0.2434
mid-SNR accuracy preserved: 0.7073
high-SNR accuracy preserved: 0.8039
overall accuracy improves: 0.5416 -> 0.5604
```

The selected threshold is `-6 dB`, which is intuitive: below or equal to this
point, the low-SNR expert is useful; above this point, the I/Q + A/P fusion
expert is much stronger.

### Conclusion

Guarded SNR-MoE is the current final method and the strongest project result.
It is a literature-guided, original combination rather than a direct copy of a
single paper.

中文结论：

```text
Guarded SNR-MoE 达成了我们设定的目标：在保住 mid/high-SNR 的同时提高 low-SNR，并且 overall accuracy 达到当前最高的 0.5604。这可以作为本项目最终的小创新方案。
```
