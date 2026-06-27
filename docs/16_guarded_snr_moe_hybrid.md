# Guarded SNR-MoE Hybrid / 保中高 SNR 的低 SNR 混合专家方案

## English Summary

This stage implements a custom hybrid method designed around the project goal:

```text
Improve low-SNR accuracy while preserving mid/high-SNR performance.
```

The final method is called:

```text
Guarded SNR-MoE
```

It combines ideas from several literature directions:

- MoE-AMC / GAMC: SNR-aware expert routing.
- TADCNN / threshold-denoising methods: low-SNR denoising before recognition.
- DP-DRSN / residual shrinkage methods: adaptive feature shrinkage.
- SE-MSFN / multi-scale attention: multi-scale feature extraction with channel attention.
- MLDNN: I/Q and amplitude-phase representations are complementary.

## 1. Design Goal

Previous experiments showed a clear trade-off:

- I/Q + A/P fusion is strong in mid/high SNR.
- Low-SNR shrinkage expert is strong in low SNR but weak in mid/high SNR.
- A single model struggles to optimize both regions at the same time.

Therefore, the final design uses expert routing:

```text
if SNR <= selected threshold:
    use low-SNR shrinkage multi-scale expert
else:
    use I/Q + A/P fusion expert
```

The selected threshold is not tuned on the test set. It is selected on the
validation set using a guarded objective:

```text
maximize validation low-SNR accuracy
subject to preserving mid/high-SNR accuracy
```

## 2. Low-SNR Expert

Script:

```text
scripts/22_train_low_snr_shrinkage_msnet.py
```

Main components:

- Train only on `SNR <= -6 dB` samples.
- Residual shrinkage blocks suppress low-magnitude noisy feature components.
- Multi-scale convolution extracts local patterns at different receptive fields.
- Squeeze-and-Excitation attention reweights channels.

Result:

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| Low-SNR shrinkage expert | 0.2581 | 0.1375 | 0.2434 | 0.3209 | 0.2414 |

Interpretation:

```text
The low-SNR expert is not a good all-SNR model, but it is the best model in the
very-low/low-SNR region. This is exactly why it should be used only as a low-SNR
expert.
```

## 3. High-SNR Expert

Script:

```text
scripts/21_train_iq_ap_fusion.py
```

Main components:

- I/Q branch.
- Amplitude/phase branch using amplitude, cos(phase), and sin(phase).
- Feature-level fusion.

Result:

| Model | Overall | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.1695 | 0.7073 | 0.8039 |

Interpretation:

```text
I/Q + A/P fusion is fragile at low SNR but strongest in mid/high SNR. It is
therefore a good high-SNR expert.
```

## 4. Guarded SNR-MoE

Script:

```text
scripts/23_guarded_snr_moe.py
```

Run command:

```powershell
cd D:\CodexProjects\amc-radioml-project
python scripts\23_guarded_snr_moe.py --run-name guarded_snr_moe_shrinkage_iqap
```

Selected threshold:

```text
SNR <= -6 dB -> low-SNR shrinkage expert
SNR >  -6 dB -> I/Q + A/P fusion expert
```

Final result:

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |
| Guarded SNR-MoE | 0.5604 | 0.1375 | 0.2434 | 0.7073 | 0.8039 |

## 5. Why This Solves the Current Goal

Compared with the previous best overall method:

```text
SNR hard routing overall: 0.5416
Guarded SNR-MoE overall:  0.5604
```

Compared with the previous best low-SNR baseline:

```text
CNN quick low-SNR <= -6:       0.2145
Guarded SNR-MoE low-SNR <= -6: 0.2434
```

Compared with the best mid/high-SNR model:

```text
I/Q + A/P fusion mid-SNR:  0.7073
Guarded SNR-MoE mid-SNR:  0.7073

I/Q + A/P fusion high-SNR: 0.8039
Guarded SNR-MoE high-SNR: 0.8039
```

So the final method achieves the exact target:

```text
Low-SNR accuracy improves while mid/high-SNR accuracy is preserved.
```

## 6. Chinese Conclusion

```text
Guarded SNR-MoE 是目前最符合项目目标的方案。它不是简单堆模型，而是把文献中的几条有效思路组合起来：MoE 的 SNR 分治、残差收缩/阈值去噪、多尺度注意力，以及 I/Q + A/P 多表示融合。最终结果显示，该方法在保住中高 SNR 表现的同时，把低 SNR 准确率从 CNN quick 的 0.2145 提升到 0.2434，并把 overall accuracy 提升到 0.5604。
```

## 7. Report-Ready Claim

```text
We propose a guarded SNR-aware mixture-of-experts strategy for RadioML 2016.10A
AMC. A residual shrinkage multi-scale expert is trained specifically for low-SNR
signals, while an I/Q + amplitude-phase fusion network is used for mid/high-SNR
signals. A validation-selected SNR threshold routes samples between experts.
The proposed method improves overall accuracy to 56.04% and low-SNR accuracy
to 24.34%, while preserving the strongest mid/high-SNR performance.
```
