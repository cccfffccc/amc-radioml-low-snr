# Literature-Guided Low-SNR Trials / 文献启发的低 SNR 尝试

## English Summary

This stage reviews several low-SNR AMC research directions from the provided
literature notes and selects feasible methods for the current RadioML project.
Two methods were implemented and tested immediately:

1. SNR-aware hard routing, inspired by mixture-of-experts AMC.
2. I/Q + amplitude-phase fusion, inspired by multi-representation fusion.

A final combined method was then implemented:

```text
Guarded SNR-MoE = low-SNR shrinkage expert + I/Q + A/P high-SNR expert
```

## 1. Candidate Selection

The source document groups low-SNR AMC methods into five directions:

- denoising-enhanced AMC
- multi-modal / multi-task fusion
- mixture-of-experts and SNR-aware routing
- attention / Transformer models
- few-shot / semi-supervised / self-supervised learning

For our current project, the most feasible candidates are:

| Direction | Representative Idea | Feasibility | Project Decision |
|---|---|---:|---|
| MoE / SNR-aware routing | Use different experts for different SNR ranges | High | Implement now |
| MLDNN-style fusion | Fuse I/Q and amplitude-phase representations | High | Implement now |
| SE / multi-scale attention | Add channel attention and multi-scale convolution | Medium | Good next ablation |
| Denoising autoencoder | Denoise before classification | Medium | Later, needs careful target design |
| Self-supervised learning | Pretrain representations with unlabeled data | Low for current stage | Future work |

中文说明：

```text
我们优先选择了“能在当前代码结构上快速落地、能和已有 baseline 公平比较、能产生清晰实验结论”的方案。过重的 Transformer、自监督预训练和复杂图像化方法暂时不作为第一批尝试。
```

## 2. Trial 1: SNR-Aware Hard Routing

Literature inspiration:

```text
MoE-AMC / GAMC: different SNR regions may require different experts.
```

Implementation:

- Low-SNR expert: `cnn_baseline_quick`
- High-SNR expert: `rescnn_baseline`
- Routing rule: use validation set to select an SNR threshold.
- Selected threshold: `SNR <= -8 dB` uses quick CNN; higher SNR uses ResCNN.
- Script: `scripts/20_snr_hard_routing_ensemble.py`

Result:

| Model | Overall | Low SNR <= -6 | Mid SNR -4..2 | High SNR >= 4 |
|---|---:|---:|---:|---:|
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.2136 | 0.6882 | 0.7964 |

Interpretation:

```text
SNR-aware hard routing is the current best overall method. It improves overall
accuracy from 0.5310 to 0.5416 by combining the low-SNR advantage of quick CNN
with the mid/high-SNR advantage of ResCNN.
```

中文结论：

```text
SNR 分治是目前最成功的文献启发方案。它不是训练一个更复杂的单模型，而是承认不同 SNR 区间的最优模型不同，用验证集选择阈值后进行专家路由。这条线很适合写成项目创新点。
```

## 3. Trial 2: I/Q + A/P Fusion

Literature inspiration:

```text
MLDNN: I/Q and amplitude-phase representations may provide complementary
information under different SNR conditions.
```

Implementation:

- I/Q branch: raw two-channel I/Q sequence.
- A/P branch: amplitude, cos(phase), sin(phase).
- Fusion: concatenate branch features and classify.
- Script: `scripts/21_train_iq_ap_fusion.py`

Result:

| Model | Overall | Low SNR <= -6 | Mid SNR -4..2 | High SNR >= 4 |
|---|---:|---:|---:|---:|
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.1695 | 0.7073 | 0.8039 |

Interpretation:

```text
I/Q + A/P fusion does not improve overall accuracy over ResCNN, mainly because
low-SNR accuracy drops. However, it becomes the best model in mid-SNR and
high-SNR regions, showing that amplitude-phase information is useful when the
signal structure is clear enough.
```

中文结论：

```text
多表示融合没有成为 overall 最强模型，但它证明了幅相/极坐标表示在中高 SNR 下有价值。这个结果可以作为很好的 ablation：多模态信息有效，但低 SNR 下相位和幅度特征仍容易被噪声破坏。
```

## 4. Updated Best Models

| Metric | Best Model | Value |
|---|---|---:|
| Overall | SNR hard routing | 0.5416 |
| Very low SNR <= -12 | CNN quick | 0.1279 |
| Low SNR <= -6 | CNN quick | 0.2145 |
| Mid SNR -4..2 | I/Q + A/P fusion | 0.7073 |
| High SNR >= 4 | I/Q + A/P fusion | 0.8039 |
| SNR = 0 dB | I/Q + A/P fusion | 0.7733 |
| SNR = 18 dB | I/Q + A/P fusion | 0.8121 |

## 5. Next Feasible Trial

The originally recommended next experiment was:

```text
SE / multi-scale attention ResCNN
```

This idea has now been partially integrated into the final low-SNR expert using
multi-scale convolution and SE-style channel attention.

## 6. Final Combined Trial: Guarded SNR-MoE

The final method combines several literature directions:

- MoE-AMC / GAMC: SNR-aware expert routing.
- TADCNN / DP-DRSN: low-SNR denoising and residual shrinkage.
- SE-MSFN: multi-scale convolution and channel attention.
- MLDNN: I/Q and amplitude-phase representations.

Implementation:

- Low expert: `low_snr_shrinkage_msnet`
- High expert: `iq_ap_fusion`
- Routing threshold selected on validation set.
- Selected threshold: `SNR <= -6 dB` uses the low-SNR expert.
- Script: `scripts/23_guarded_snr_moe.py`

Final comparison:

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |
| Guarded SNR-MoE | 0.5604 | 0.1375 | 0.2434 | 0.7073 | 0.8039 |

Key conclusion:

```text
Guarded SNR-MoE achieves the intended goal: it improves low-SNR accuracy while
preserving mid/high-SNR performance.
```

中文结论：

```text
最终方案已经不只是复刻某一篇论文，而是把多篇论文中的可落地方向组合成我们自己的方案：低 SNR 用残差收缩多尺度专家，中高 SNR 用 I/Q + A/P 融合专家，再通过验证集选择的 SNR 阈值进行路由。结果证明该方案同时提升了 low-SNR 和 overall accuracy，并保住了 mid/high-SNR。
```

## 7. Remaining Feasible Extensions

Possible next refinements:

- replace hard routing with a small learned gate
- add confidence-based fallback near the SNR boundary
- pretrain the low-SNR shrinkage expert with a denoising or masked-reconstruction objective
- compare against a low-SNR expert trained with mild augmentation

Do not prioritize yet:

- full Transformer: higher cost, less friendly on CPU
- self-supervised contrastive pretraining: good research direction but too large for this stage
- complex image-based SPWVD / constellation-image fusion: interesting but would expand preprocessing and reporting scope significantly

## 8. Current Project Claim

The strongest current claim is:

```text
Inspired by mixture-of-experts AMC, residual shrinkage denoising, multi-scale
attention, and multi-representation fusion, the proposed Guarded SNR-MoE
improves overall RadioML 2016.10A accuracy to 0.5604 and low-SNR accuracy to
0.2434 while preserving the strongest mid/high-SNR performance.
```
