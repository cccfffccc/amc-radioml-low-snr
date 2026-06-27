# Stage 5 Residual CNN Improvement / 残差 CNN 改进

## English Summary

This stage tests a structural model improvement: replacing the lightweight CNN
with a 1D residual CNN. Unlike weighting or augmentation tweaks, this is a model
architecture improvement and provides a stronger candidate for final project
results. The experiment improves overall accuracy from 0.5169 to 0.5310.

## 1. Motivation

Previous low-SNR-oriented training strategies did not improve performance.

The next more meaningful direction is:

```text
Improve model capacity and trainability using residual blocks.
```

Residual connections help deeper networks train more stably by allowing each
block to learn a residual correction instead of a full transformation.

## 2. Model Design

The ResCNN uses:

- Conv1d stem
- ResidualBlock1D with 64 channels
- projection to 128 channels
- multiple ResidualBlock1D layers
- adaptive average pooling
- dropout
- linear classifier

## 3. Run Command

```powershell
cd D:\CodexProjects\amc-radioml-project
python scripts\19_train_rescnn_baseline.py --epochs 8 --max-train-per-group 300 --max-val-samples 16000 --batch-size 256 --run-name rescnn_baseline
```

## 4. Results

Comparison with the previous strongest CNN:

| Model | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |

Detailed ResCNN metrics:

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

## 5. Interpretation

The residual CNN gives a modest but meaningful structural improvement over the
stronger CNN baseline. The largest gain appears in the mid-SNR transition region
(`-4..2 dB`), where accuracy increases from 0.6453 to 0.6882. High-SNR accuracy
also improves slightly.

However, very low-SNR robustness is still not solved. The low-SNR grouped score
is only slightly higher than the stronger CNN and remains lower than the quick
CNN under the `<= -6 dB` grouped metric.

中文结论：

```text
ResCNN 是目前最适合作为最终主模型的方案：它不是简单调参，而是结构性改进，并且在 overall、mid-SNR 和 high-SNR 指标上超过 stronger CNN baseline。但它并没有真正解决极低信噪比识别问题，因此最终报告应写成“结构改进提升了中高 SNR 和总体性能，低 SNR 鲁棒性仍是开放问题”。
```
