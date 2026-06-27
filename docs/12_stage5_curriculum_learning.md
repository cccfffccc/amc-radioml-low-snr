# Stage 5 Curriculum Learning / 课程学习

## English Summary

This experiment tests an SNR-based curriculum learning strategy. The model is
first trained on clearer medium/high-SNR samples, then gradually exposed to
lower-SNR samples, and finally trained on all SNR levels.

## 1. Motivation

Previous low-SNR attempts using weighting and broad augmentation did not improve
over the CNN baseline. A more structured strategy is curriculum learning:

```text
learn easier examples first, then gradually introduce harder examples.
```

For RadioML:

```text
high SNR samples are easier
low SNR samples are harder
```

## 2. Curriculum Schedule

Current schedule:

```text
Stage 1: train on SNR >= 0 dB
Stage 2: train on SNR >= -6 dB
Stage 3: train on all SNR values
```

Default epochs:

```text
2 + 3 + 3 = 8 epochs
```

## 3. Run Command

```powershell
cd D:\CodexProjects\amc-radioml-project
python scripts\17_train_cnn_curriculum.py --epochs-stage1 2 --epochs-stage2 3 --epochs-stage3 3 --max-train-per-group 300 --max-val-samples 16000 --run-name cnn_curriculum_snr
```

## 4. Evaluation

Compare against:

```text
cnn_baseline_stronger
```

Key metrics:

- overall test accuracy
- low-SNR accuracy
- mid-SNR accuracy
- high-SNR accuracy
- accuracy-by-SNR curve

## 5. Experiment Result

Run:

```text
cnn_curriculum_snr
```

Schedule:

```text
Stage 1: SNR >= 0 dB, 2 epochs
Stage 2: SNR >= -6 dB, 3 epochs
Stage 3: all SNR, 3 epochs
```

Result:

| Run | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN baseline stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |
| CNN curriculum SNR | 0.4670 | 0.1167 | 0.6324 | 0.7346 |

Selected accuracy by SNR:

| SNR (dB) | Accuracy |
|---:|---:|
| -20 | 0.0909 |
| -10 | 0.0952 |
| -6 | 0.2642 |
| 0 | 0.6976 |
| 6 | 0.7315 |
| 18 | 0.7315 |

Generated files:

- `models/cnn_curriculum_snr.pt`
- `experiments/cnn_curriculum_snr_history.csv`
- `experiments/cnn_curriculum_snr_metrics.json`
- `reports/figures/cnn_curriculum_snr_training_history.png`
- `reports/figures/cnn_curriculum_snr_accuracy_by_snr.png`
- `reports/figures/cnn_curriculum_snr_confusion_matrix.png`

## 6. Analysis

This curriculum attempt did not improve over the stronger CNN baseline.

Main observations:

- Overall accuracy decreased from 51.69% to 46.70%.
- Low-SNR accuracy decreased from 18.48% to 11.67%.
- Mid-SNR accuracy remained close but slightly lower than stronger baseline.
- High-SNR accuracy also decreased.

Possible reasons:

1. The early high-SNR stages made the model specialize in clearer signal
   structures.
2. The final all-SNR stage was not long enough to adapt to very low-SNR samples.
3. The curriculum schedule may have introduced distribution shift between
   training stages.
4. Very low-SNR samples may need explicit objectives or architecture changes,
   not only staged exposure.

## 7. Conclusion

This curriculum learning attempt is a useful negative result.

Correct interpretation:

```text
The tested SNR curriculum schedule did not improve low-SNR robustness. It
reduced both overall accuracy and low-SNR accuracy compared with the stronger
CNN baseline.
```

Next, a better strategy should either:

- use validation-driven model selection with grouped SNR metrics
- try milder augmentation without full phase randomization
- train a stronger architecture
- evaluate low-SNR and high-SNR trade-offs explicitly
