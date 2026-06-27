# Low-SNR Robust Automatic Modulation Classification with Guarded SNR-MoE

## Abstract

This project studies automatic modulation classification (AMC) from raw wireless
I/Q samples under different signal-to-noise ratio (SNR) conditions. A complete
experimental pipeline is built from synthetic signal generation to RadioML
2016.10A model evaluation. Traditional handcrafted-feature baselines, CNN
baselines, residual CNN, I/Q + amplitude-phase fusion, low-SNR residual
shrinkage experts, and SNR-aware routing strategies are compared.

The final method, Guarded SNR-MoE, routes low-SNR samples to a residual
shrinkage multi-scale expert and mid/high-SNR samples to an I/Q +
amplitude-phase fusion expert. This improves low-SNR accuracy while preserving
mid/high-SNR performance. On RadioML 2016.10A, Guarded SNR-MoE reaches an
overall accuracy of 56.04%, a low-SNR accuracy of 24.34% for SNR <= -6 dB, a
mid-SNR accuracy of 70.73%, and a high-SNR accuracy of 80.39%.

## 1. Problem Definition

Automatic modulation classification aims to infer the modulation type of a
received signal from I/Q samples. This is useful for cognitive radio, spectrum
monitoring, and wireless signal analysis.

The key difficulty in this project is low-SNR recognition. At low SNR, noise
obscures modulation-specific signal structure, so a model that performs well at
mid/high SNR may not be optimal at low SNR.

Main research questions:

```text
Can raw I/Q signals be classified into modulation types?
How does accuracy change across SNR?
Can low-SNR accuracy be improved without sacrificing mid/high-SNR accuracy?
```

## 2. Dataset and Split

Dataset:

```text
RadioML 2016.10A
```

Summary:

```text
11 modulation classes
20 SNR values from -20 dB to 18 dB
220000 total examples
Each sample shape: (2, 128)
```

The project uses a fixed stratified train/validation/test split by `(class,
SNR)`:

```text
train: 154000
val:    33000
test:   33000
```

## 3. Baselines

The project first evaluates traditional handcrafted-feature methods:

| Method | Accuracy |
|---|---:|
| Nearest Centroid | 0.2348 |
| Gaussian NB | 0.3224 |
| KNN k=15 subset | 0.3750 |

Deep learning baselines then improve performance:

| Method | Overall | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.2145 | 0.5876 | 0.7256 |
| CNN stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |

The ResCNN improves overall and mid/high-SNR accuracy, but it does not improve
low-SNR accuracy. This motivates SNR-aware model design.

## 4. Literature-Inspired Trials

Several low-SNR strategies were tested:

| Trial | Outcome |
|---|---|
| Low-SNR weighting + augmentation | Did not improve over CNN baseline |
| Low-SNR weighting only | Did not improve over CNN baseline |
| SNR curriculum learning | Reduced overall and low-SNR performance |
| SNR hard routing | Improved overall accuracy to 0.5416 |
| I/Q + A/P fusion | Best mid/high-SNR single model |
| Low-SNR shrinkage expert | Best low-SNR specialist |

Negative results were kept as ablations because they clarify which simple
strategies do not solve low-SNR robustness.

## 5. Proposed Method: Guarded SNR-MoE

The final method is a guarded SNR-aware mixture-of-experts strategy:

```text
if SNR <= -6 dB:
    use low-SNR residual shrinkage multi-scale expert
else:
    use I/Q + amplitude-phase fusion expert
```

The threshold is selected using validation data. It is not tuned on the test
set.

### 5.1 Low-SNR Expert

The low-SNR expert is trained only on `SNR <= -6 dB` examples. It uses:

- residual shrinkage blocks;
- multi-scale 1D convolutions;
- channel attention;
- adaptive average pooling and a linear classifier.

This model is not intended as an all-SNR classifier. It is designed as a
specialist for very noisy samples.

### 5.2 Mid/High-SNR Expert

The mid/high-SNR expert uses two branches:

- raw I/Q sequence branch;
- amplitude-phase branch using amplitude, `cos(phase)`, and `sin(phase)`.

The two feature vectors are concatenated before classification. This model
performs best in mid/high-SNR regions.

## 6. Results

Final grouped comparison:

| Method | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |
| Low-SNR shrinkage expert | 0.2581 | 0.1375 | 0.2434 | 0.3209 | 0.2414 |
| **Guarded SNR-MoE** | **0.5604** | **0.1375** | **0.2434** | **0.7073** | **0.8039** |

Key improvements:

```text
CNN quick low-SNR <= -6:       0.2145
Guarded SNR-MoE low-SNR <= -6: 0.2434

SNR hard routing overall:      0.5416
Guarded SNR-MoE overall:       0.5604

I/Q + A/P fusion mid/high:     0.7073 / 0.8039
Guarded SNR-MoE mid/high:      0.7073 / 0.8039
```

Thus, Guarded SNR-MoE meets the target: low-SNR accuracy improves while
mid/high-SNR accuracy is preserved.

## 7. Error Analysis

Very-low-SNR AMC remains difficult. Even the best low-SNR expert reaches only
13.75% average accuracy for SNR <= -12 dB. This is still better than the other
tested models, but the absolute value remains low.

The results suggest:

- mid/high-SNR performance benefits from richer signal representations;
- low-SNR performance benefits from a dedicated expert;
- a single all-SNR model tends to trade low-SNR performance against mid/high-SNR
  performance;
- SNR-aware routing is a practical way to combine specialists.

## 8. Limitations

- The routing threshold uses known SNR labels. In a real deployment, SNR would
  need to be estimated.
- The low-SNR improvement is meaningful but still modest in absolute terms.
- The project evaluates RadioML 2016.10A only.
- Heavy self-supervised pretraining and learned gating were not fully explored.

## 9. Future Work

Possible extensions:

- replace hard SNR routing with a learned gating network;
- add uncertainty/confidence-based routing near the SNR boundary;
- pretrain the low-SNR expert with denoising or masked reconstruction;
- evaluate on RadioML 2018.01A;
- compare against more Transformer-based architectures.

## 10. Conclusion

This project demonstrates a complete and reproducible AMC workflow. Traditional
handcrafted baselines are outperformed by CNN-based models. ResCNN improves
overall and mid/high-SNR performance, while I/Q + amplitude-phase fusion becomes
the strongest mid/high-SNR expert. A dedicated residual shrinkage multi-scale
expert improves low-SNR recognition. The final Guarded SNR-MoE combines these
specialists and achieves the best overall result while preserving mid/high-SNR
accuracy.
