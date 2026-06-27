# Stage 5 低 SNR 鲁棒性改进 / Low-SNR Robustness Improvement

## English Summary

Stage 5 introduces a controlled improvement over the CNN baseline: low-SNR
weighted training with signal-domain I/Q data augmentation. The goal is to test
whether emphasizing difficult low-SNR examples and applying realistic signal
perturbations can improve robustness.

## 1. 本阶段目标

Stage 4 的 CNN baseline 显示：

```text
CNN quick baseline test accuracy = 49.36%
```

但低 SNR 下仍然接近随机猜测。因此 Stage 5 的核心问题是：

```text
能否通过低 SNR 加权训练和信号域数据增强，提高模型的低信噪比鲁棒性？
```

## 2. 改进方法

本阶段使用两类改进：

### Low-SNR Weighted Training

训练时对低 SNR 样本赋予更高 loss 权重：

```text
SNR <= -6 dB: weight = 2.0
-6 dB < SNR <= 2 dB: weight = 1.3
SNR > 2 dB: weight = 1.0
```

这样模型在训练时会更重视困难低 SNR 样本。

### Signal-Domain Data Augmentation

只对训练集进行轻量 I/Q 增强：

- phase rotation：相位旋转
- amplitude scaling：幅度缩放
- time shift：时间平移
- light noise：轻微噪声扰动

验证集和测试集不做增强。

## 3. 运行方式

```powershell
cd D:\CodexProjects\amc-radioml-project
python scripts\15_train_cnn_low_snr_aug.py --epochs 3 --max-train-per-group 200 --run-name cnn_low_snr_aug_quick
```

## 4. 输出文件

- `models/cnn_low_snr_aug_quick.pt`
- `experiments/cnn_low_snr_aug_quick_history.csv`
- `experiments/cnn_low_snr_aug_quick_metrics.json`
- `reports/figures/cnn_low_snr_aug_quick_training_history.png`
- `reports/figures/cnn_low_snr_aug_quick_accuracy_by_snr.png`
- `reports/figures/cnn_low_snr_aug_quick_confusion_matrix.png`

## 5. 评价重点

本阶段不只看 overall accuracy，还要比较：

- low-SNR accuracy
- mid-SNR accuracy
- high-SNR accuracy
- accuracy-by-SNR curve
- confusion matrix

如果 low-SNR 有提升但 high-SNR 略有下降，需要分析 trade-off，而不是简单判断好坏。

## 6. 第一次实验结果 / First Experiment Results

本阶段完成了两个 quick ablation：

1. `cnn_low_snr_aug_quick`：低 SNR 加权 + 信号域数据增强
2. `cnn_low_snr_weighted_quick`：仅低 SNR 加权，关闭数据增强

对比结果：

| Run | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN baseline quick | 0.4936 | 0.2145 | 0.5876 | 0.7256 |
| Low-SNR weighted + aug | 0.4597 | 0.1680 | 0.5741 | 0.6942 |
| Low-SNR weighted only | 0.4882 | 0.2096 | 0.5911 | 0.7155 |

生成文件：

- `reports/figures/cnn_variant_comparison_accuracy_by_snr.png`
- `experiments/cnn_low_snr_aug_quick_metrics.json`
- `experiments/cnn_low_snr_weighted_quick_metrics.json`

## 7. 结果分析 / Result Analysis

第一次改进尝试没有超过普通 CNN baseline。

观察：

- 低 SNR 加权 + 数据增强整体下降最明显。
- 仅低 SNR 加权与 baseline 接近，但 overall accuracy 仍略低。
- 仅低 SNR 加权在 mid SNR `-4..2 dB` 区间有非常小的提升。
- 极低 SNR `<= -6 dB` 没有改善。

可能原因：

1. 极低 SNR 样本本身信息量非常有限，简单加权无法凭空恢复可分辨结构。
2. 当前数据增强可能过强，尤其随机相位旋转和额外噪声会增加训练难度。
3. quick setting 只训练 3 个 epoch，增强策略可能需要更长训练才能稳定。
4. 加权低 SNR 会改变优化目标，可能牺牲中高 SNR 表现。

## 8. 阶段结论 / Stage Conclusion

当前策略不能作为最终改进结果。

更专业的结论是：

```text
Low-SNR weighted training and broad signal-domain augmentation did not improve the quick CNN baseline under the current settings. The result suggests that low-SNR robustness requires more careful augmentation design, longer training, or a different strategy such as curriculum learning or SNR-specific evaluation-driven model selection.
```

中文总结：

```text
第一次低 SNR 改进尝试没有成功。加权训练和较强的数据增强没有提升整体准确率，也没有改善极低 SNR 表现。后续应采用更温和的增强策略、延长训练，或尝试更明确的 curriculum learning / SNR-aware training 方法。
```
