# SNR-Aware Model Selection / 按 SNR 分组的模型选择

## English Summary

This stage summarizes all CNN variants using grouped SNR metrics. Instead of
claiming that every attempted improvement works, it compares models under
different evaluation goals: overall accuracy, low-SNR accuracy, mid-SNR
accuracy, and high-SNR accuracy.

## 1. Motivation

Previous experiments showed:

- CNN baseline outperforms traditional handcrafted-feature baselines.
- Stronger CNN improves overall and high-SNR performance.
- Low-SNR weighting and broad augmentation did not improve robustness.
- The tested SNR curriculum also failed.
- A residual CNN improves overall, mid-SNR, and high-SNR performance.
- Literature-guided SNR hard routing further improves overall performance.
- I/Q + A/P fusion becomes the best mid/high-SNR single model.
- Guarded SNR-MoE combines a low-SNR shrinkage expert with I/Q + A/P fusion and
  becomes the best overall method.

Therefore, the project should not force a false improvement claim. A more
professional conclusion is to evaluate models with SNR-aware metrics and analyze
trade-offs.

## 2. Grouped Metrics

The following metrics are used:

```text
overall
very_low_snr_le_minus12
low_snr_le_minus6
mid_snr_minus4_to_2
high_snr_ge_4
snr_0
snr_18
```

These metrics answer different questions:

- overall: general performance
- low SNR: robustness under severe noise
- mid SNR: transition region
- high SNR: performance when signal structure is clear

## 3. Run Command

```powershell
cd D:\CodexProjects\amc-radioml-project
python scripts\18_snr_aware_model_selection.py
```

## 4. Outputs

- `experiments/snr_aware_model_selection.csv`
- `experiments/snr_aware_model_selection.json`
- `reports/figures/snr_aware_model_selection_grouped_metrics.png`

## 5. Interpretation Rule

Do not claim:

```text
Low-SNR weighting or curriculum learning improves the model.
```

Correct interpretation:

```text
The attempted low-SNR-oriented weighting/curriculum strategies did not
outperform the stronger CNN baseline. ResCNN improves the main architecture,
and SNR-aware hard routing is now the best overall method. Very-low-SNR
robustness remains an open challenge.
The final Guarded SNR-MoE further improves low-SNR and overall performance
while preserving mid/high-SNR performance.
```

## 6. Current Results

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
| Low-SNR shrinkage expert | 0.2581 | 0.1375 | 0.2434 | 0.3209 | 0.2414 |
| Guarded SNR-MoE | 0.5604 | 0.1375 | 0.2434 | 0.7073 | 0.8039 |

Best by metric:

| Metric | Best Model | Value |
|---|---|---:|
| Overall | Guarded SNR-MoE | 0.5604 |
| Very low SNR <= -12 | Low-SNR shrinkage expert | 0.1375 |
| Low SNR <= -6 | Low-SNR shrinkage expert | 0.2434 |
| Mid SNR -4..2 | I/Q + A/P fusion | 0.7073 |
| High SNR >= 4 | I/Q + A/P fusion | 0.8039 |
| SNR = 0 dB | I/Q + A/P fusion | 0.7733 |
| SNR = 18 dB | I/Q + A/P fusion | 0.8121 |

## 7. Stage Conclusion

The SNR-aware evaluation shows a clear trade-off:

```text
Guarded SNR-MoE is the best overall method. The low-SNR shrinkage expert is the
best low-SNR model, while I/Q + A/P fusion is the strongest mid-SNR and high-SNR
model. The final routing method combines these strengths.
```

Therefore, the main project conclusion should be:

```text
CNN models clearly outperform traditional handcrafted-feature baselines on
RadioML 2016.10A. The residual CNN provides a modest but meaningful structural
improvement over the stronger CNN baseline. Literature-guided SNR hard routing
then improves the overall result further by combining low-SNR and high-SNR
specialists. The final Guarded SNR-MoE improves low-SNR accuracy while
preserving mid/high-SNR performance. Very-low-SNR modulation classification
remains difficult, but the final method is the first successful low-SNR-focused
improvement in this project.
```

This is a credible and technically honest conclusion.
