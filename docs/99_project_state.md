# Project State / 项目状态锚点

Last updated: after Guarded SNR-MoE final hybrid.

## 1. Project Goal

项目主题：

```text
低信噪比条件下的自动调制识别方法研究
Low-SNR Robust Automatic Modulation Classification
```

项目定位：

```text
规范复现 + 系统评估 + 小改进
```

核心研究问题：

```text
Can we classify wireless modulation types from raw I/Q samples, and how does
performance change under different SNR conditions?

Can simple low-SNR-oriented training strategies improve robustness compared
with a CNN baseline?

Can a residual CNN provide a more meaningful structural improvement than
weighting/augmentation-only strategies?

Can literature-guided SNR-aware routing or multi-representation fusion improve
the current RadioML AMC system?

Can a guarded expert-routing method improve low-SNR accuracy while preserving
mid/high-SNR accuracy?
```

## 2. Workspace

项目路径：

```text
D:\CodexProjects\amc-radioml-project
```

关键目录：

```text
data/raw/radioml2016_10a/          # RadioML raw pkl
data/processed/radioml2016_10a/    # processed npz, label mapping, splits
scripts/                           # runnable scripts
src/amc/                           # reusable code
docs/                              # learning notes and stage docs
experiments/                       # logs, metrics, CSV summaries
reports/figures/                   # generated figures
models/                            # saved checkpoints
```

## 3. Completed Stages

### Stage 1: Synthetic I/Q Fundamentals

Completed:

- Generated synthetic BPSK, QPSK, and 16QAM I/Q signals.
- Added AWGN under different SNR values.
- Visualized constellations and waveforms.
- Built nearest-centroid baseline.

Key result:

```text
Synthetic nearest-centroid baseline overall accuracy: 0.6861
Main confusion: QPSK vs 16QAM
```

Key files:

```text
scripts/01_generate_synthetic_iq.py
scripts/02_visualize_iq.py
scripts/03_nearest_centroid_baseline.py
scripts/04_plot_snr_effect.py
docs/05_stage1_notes.md
```

### Stage 2: Traditional ML on Synthetic Data

Completed:

- Compared nearest-centroid, KNN, and Gaussian NB.
- Performed KNN k sweep.
- Generated accuracy-by-SNR and confusion matrix figures.

Key results:

```text
Nearest Centroid: 0.6861
KNN k=5:          0.8194
Gaussian NB:      0.7417
KNN k=15:         0.8435
```

Key conclusion:

```text
Handcrafted features contain useful modulation information on simple synthetic
data, but QPSK and 16QAM remain a major confusion pair.
```

Key files:

```text
scripts/05_traditional_ml_baselines.py
scripts/06_knn_k_sweep.py
docs/06_stage2_traditional_ml.md
docs/07_stage2_notes.md
```

### Stage 3: RadioML Dataset Integration

Completed:

- Downloaded and placed `RML2016.10a_dict.pkl`.
- Inspected RadioML 2016.10A structure.
- Visualized RadioML I/Q examples.
- Converted raw dictionary to processed `.npz`.
- Created fixed train/validation/test split.

RadioML summary:

```text
Modulation classes: 11
SNR values: 20
Total examples: 220000
Raw sample shape per example: (2, 128)
```

Classes:

```text
8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM
```

SNR values:

```text
-20, -18, -16, -14, -12, -10, -8, -6, -4, -2,
0, 2, 4, 6, 8, 10, 12, 14, 16, 18
```

Processed dataset:

```text
data/processed/radioml2016_10a/radioml2016_10a_dataset.npz
x shape:   (220000, 2, 128)
y shape:   (220000,)
snr shape: (220000,)
```

Split:

```text
split strategy: stratified by (class, SNR)
train: 154000
val:    33000
test:   33000
```

Key files:

```text
scripts/07_inspect_radioml.py
scripts/08_visualize_radioml_examples.py
scripts/09_prepare_radioml_dataset.py
scripts/10_check_processed_radioml.py
scripts/11_create_radioml_splits.py
scripts/12_check_radioml_splits.py
docs/08_stage3_radioml_dataset.md
```

### Stage 3.5: RadioML Traditional Baseline

Completed:

- Applied handcrafted features to RadioML.
- Compared nearest-centroid, Gaussian NB, and subset-based KNN.

Key results:

```text
Nearest Centroid: 0.2348
Gaussian NB:      0.3224
KNN k=15 subset:  0.3750
```

Key conclusion:

```text
Traditional handcrafted features perform much worse on RadioML than on the
synthetic dataset. This motivates CNN models on raw I/Q sequences.
```

Key files:

```text
scripts/13_radioml_traditional_baselines.py
docs/09_stage3_5_radioml_traditional_baseline.md
reports/figures/radioml_traditional_accuracy_by_snr.png
reports/figures/radioml_traditional_confusion_matrix_knn_k15_subset.png
```

### Stage 4: CNN Baseline

Completed:

- Implemented lightweight 1D CNN baseline.
- Trained CPU quick baseline.
- Evaluated on full test set.

CNN architecture:

```text
Conv1d(2 -> 64) + BN + ReLU + MaxPool
Conv1d(64 -> 128) + BN + ReLU + MaxPool
Conv1d(128 -> 128) + BN + ReLU
AdaptiveAvgPool
Dropout
Linear(128 -> 11)
```

Quick baseline setting:

```text
run_name: cnn_baseline_quick
device: CPU
epochs: 3
train subset: 44000
validation subset: 12000
test set: 33000
```

Key result:

```text
Best validation accuracy: 0.4892
Test accuracy: 0.4936
```

Selected accuracy by SNR:

```text
-20 dB: 0.0945
-10 dB: 0.2945
0 dB:   0.6309
6 dB:   0.7248
12 dB:  0.7261
18 dB:  0.7333
```

Key conclusion:

```text
CNN quick baseline clearly outperforms the best traditional baseline
(0.4936 vs 0.3750), but very low SNR remains difficult.
```

Key files:

```text
scripts/14_train_cnn_baseline.py
docs/10_stage4_cnn_baseline.md
models/cnn_baseline_quick.pt
experiments/cnn_baseline_quick_metrics.json
reports/figures/cnn_baseline_quick_accuracy_by_snr.png
reports/figures/cnn_baseline_quick_confusion_matrix.png
reports/figures/cnn_baseline_quick_training_history.png
```

### Stage 5: First Low-SNR Improvement Attempt

Completed:

- Implemented low-SNR weighted training.
- Implemented signal-domain I/Q augmentation.
- Ran two quick ablations:
  - low-SNR weighted + augmentation
  - low-SNR weighted only
- Compared against CNN baseline.

Result table:

| Run | Test Acc | Low SNR <= -6 dB | Mid SNR -4..2 dB | High SNR >= 4 dB |
|---|---:|---:|---:|---:|
| CNN baseline quick | 0.4936 | 0.2145 | 0.5876 | 0.7256 |
| Low-SNR weighted + aug | 0.4597 | 0.1680 | 0.5741 | 0.6942 |
| Low-SNR weighted only | 0.4882 | 0.2096 | 0.5911 | 0.7155 |

Key conclusion:

```text
The first low-SNR improvement attempt did not outperform the CNN baseline.
Naive low-SNR weighting and broad signal-domain augmentation are not sufficient.
This should be reported honestly as an ablation attempt, not as a final
improvement.
```

Key files:

```text
scripts/15_train_cnn_low_snr_aug.py
scripts/16_compare_cnn_variants.py
docs/11_stage5_low_snr_improvement.md
reports/figures/cnn_variant_comparison_accuracy_by_snr.png
experiments/cnn_low_snr_aug_quick_metrics.json
experiments/cnn_low_snr_weighted_quick_metrics.json
```

### Stage 5 Continued: Curriculum, SNR-Aware Selection, and ResCNN

Completed:

- Trained stronger CNN baseline.
- Tested SNR curriculum learning.
- Built SNR-aware model selection across all CNN variants.
- Implemented and trained a residual 1D CNN.
- Re-ran SNR-aware model selection with ResCNN included.

Key results:

| Model | Overall | Low SNR <= -6 | Mid SNR -4..2 | High SNR >= 4 |
|---|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.2145 | 0.5876 | 0.7256 |
| CNN stronger | 0.5169 | 0.1848 | 0.6453 | 0.7849 |
| Low-SNR weighted + aug | 0.4597 | 0.1680 | 0.5741 | 0.6942 |
| Low-SNR weighted | 0.4882 | 0.2096 | 0.5911 | 0.7155 |
| SNR curriculum | 0.4670 | 0.1167 | 0.6324 | 0.7346 |
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |

Best by metric:

```text
overall best: ResCNN baseline, 0.5310
very low SNR <= -12 best: CNN quick, 0.1279
low SNR <= -6 best: CNN quick, 0.2145
mid SNR -4..2 best: ResCNN baseline, 0.6882
high SNR >= 4 best: ResCNN baseline, 0.7964
```

Key conclusion:

```text
ResCNN is the current best main model and provides a successful structural
improvement over the stronger CNN baseline. However, very-low/low-SNR
classification remains difficult and should be reported as a limitation.
```

Key files:

```text
scripts/17_train_cnn_curriculum.py
scripts/18_snr_aware_model_selection.py
scripts/19_train_rescnn_baseline.py
docs/12_stage5_curriculum_learning.md
docs/13_snr_aware_model_selection.md
docs/14_stage5_rescnn_improvement.md
models/rescnn_baseline.pt
experiments/rescnn_baseline_metrics.json
reports/figures/rescnn_baseline_accuracy_by_snr.png
reports/figures/rescnn_baseline_confusion_matrix.png
reports/figures/snr_aware_model_selection_grouped_metrics.png
```

### Stage 5 Continued: Literature-Guided Low-SNR Trials

Completed:

- Read the provided low-SNR AMC literature notes.
- Selected feasible directions for the current project:
  - SNR-aware hard routing, inspired by MoE-AMC / GAMC.
  - I/Q + amplitude-phase fusion, inspired by MLDNN.
  - SE / multi-scale attention ResCNN as a recommended next ablation.
- Implemented and evaluated SNR hard routing.
- Implemented and trained I/Q + A/P fusion.
- Re-ran SNR-aware model selection with the new methods.

Key results:

| Model | Overall | Low SNR <= -6 | Mid SNR -4..2 | High SNR >= 4 |
|---|---:|---:|---:|---:|
| ResCNN baseline | 0.5310 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.1695 | 0.7073 | 0.8039 |

Updated best by metric:

```text
overall best: SNR hard routing, 0.5416
very low SNR <= -12 best: CNN quick, 0.1279
low SNR <= -6 best: CNN quick, 0.2145
mid SNR -4..2 best: I/Q + A/P fusion, 0.7073
high SNR >= 4 best: I/Q + A/P fusion, 0.8039
```

Key conclusion:

```text
SNR hard routing is the current best overall method. I/Q + A/P fusion is best
for mid/high SNR. Very-low/low-SNR AMC remains difficult, so the project should
claim literature-guided improvement with an honest low-SNR limitation.
```

Key files:

```text
scripts/20_snr_hard_routing_ensemble.py
scripts/21_train_iq_ap_fusion.py
docs/15_literature_guided_low_snr_trials.md
models/iq_ap_fusion.pt
experiments/snr_hard_routing_quick_rescnn_metrics.json
experiments/iq_ap_fusion_metrics.json
reports/figures/snr_hard_routing_quick_rescnn_accuracy_by_snr.png
reports/figures/iq_ap_fusion_accuracy_by_snr.png
reports/figures/snr_aware_model_selection_grouped_metrics.png
```

### Stage 5 Final: Guarded SNR-MoE Hybrid

Completed:

- Designed a custom hybrid scheme based on the literature notes.
- Trained a dedicated low-SNR residual shrinkage multi-scale expert.
- Combined it with the I/Q + A/P fusion expert through guarded SNR routing.
- Selected the routing threshold on validation data.
- Re-ran full SNR-aware model selection.

Final method:

```text
Guarded SNR-MoE
= low_snr_shrinkage_msnet for SNR <= -6 dB
+ iq_ap_fusion for SNR > -6 dB
```

Final key results:

| Model | Overall | Very Low <= -12 | Low <= -6 | Mid -4..2 | High >= 4 |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |
| Low-SNR shrinkage expert | 0.2581 | 0.1375 | 0.2434 | 0.3209 | 0.2414 |
| Guarded SNR-MoE | 0.5604 | 0.1375 | 0.2434 | 0.7073 | 0.8039 |

Final conclusion:

```text
Guarded SNR-MoE achieves the project target: low-SNR accuracy improves while
mid/high-SNR accuracy is preserved. It is the current strongest and most
reportable method.
```

Key files:

```text
scripts/22_train_low_snr_shrinkage_msnet.py
scripts/23_guarded_snr_moe.py
docs/16_guarded_snr_moe_hybrid.md
models/low_snr_shrinkage_msnet.pt
experiments/low_snr_shrinkage_msnet_metrics.json
experiments/guarded_snr_moe_shrinkage_iqap_metrics.json
reports/figures/low_snr_shrinkage_msnet_accuracy_by_snr.png
reports/figures/guarded_snr_moe_shrinkage_iqap_accuracy_by_snr.png
```

## 4. Experiment Log

Current experiment log entries:

```text
E001_synthetic_nearest_centroid
E002_synthetic_traditional_ml_comparison
E003_knn_k_sweep
E004_radioml2016_10a_inspection
E005_radioml2016_10a_processed_dataset
E006_radioml2016_10a_stratified_splits
E007_radioml2016_10a_traditional_baselines
E008_radioml2016_10a_cnn_baseline_quick
E009_low_snr_weighting_and_augmentation_attempt
E010_radioml2016_10a_cnn_baseline_stronger
E011_snr_curriculum_learning_attempt
E012_snr_aware_model_selection
E013_rescnn_structural_improvement
E014_snr_aware_model_selection_with_rescnn
E015_literature_guided_snr_hard_routing
E016_literature_guided_iq_ap_fusion
E017_snr_aware_model_selection_with_literature_trials
E018_low_snr_shrinkage_multiscale_expert
E019_guarded_snr_moe_hybrid
```

Main log file:

```text
experiments/experiment_log.md
```

## 5. Current Project Progress

Approximate progress:

```text
88% - 90%
```

The project has a complete data pipeline, traditional baselines, CNN baselines,
documented failed low-SNR attempts, SNR-aware model selection, and a successful
ResCNN structural improvement. It now also includes literature-guided SNR
routing, multi-representation fusion experiments, and a final Guarded SNR-MoE
hybrid that improves low-SNR accuracy while preserving mid/high-SNR accuracy.

Remaining major work:

1. Write final report structure and method section.
2. Produce final comparison tables and select final figures.
3. Add focused error analysis from confusion matrix and SNR curves.
4. Polish README and CV project description.
5. Optionally run the GPU overnight low-SNR ensemble experiment.

## 6. Recommended Next Steps

Updated after stronger CNN baseline:

```text
cnn_baseline_stronger has been trained.
```

Result:

```text
test accuracy = 0.5169
low SNR <= -6 dB = 0.1848
mid SNR -4..2 dB = 0.6453
high SNR >= 4 dB = 0.7849
```

Important interpretation:

```text
The stronger baseline improves overall, mid-SNR, and high-SNR performance, but
does not improve very low-SNR performance. Low-SNR robustness needs a targeted
strategy.
```

Recommended immediate next step:

```text
Try a more targeted low-SNR strategy, preferably curriculum learning or
SNR-group validation driven model selection.
```

Potential improved strategies:

- curriculum learning: first attempt failed; do not claim improvement
- mild augmentation only: time shift + small amplitude scaling, no random full phase rotation
- SNR-specific model selection: optimize validation score over low/mid/high SNR groups
- longer training with early stopping

Latest curriculum attempt:

```text
cnn_curriculum_snr
test accuracy = 0.4670
low SNR <= -6 dB = 0.1167
mid SNR -4..2 dB = 0.6324
high SNR >= 4 dB = 0.7346
```

Interpretation:

```text
The tested curriculum schedule failed to improve over cnn_baseline_stronger.
It should be treated as a negative ablation result.
```

SNR-aware model selection after Guarded SNR-MoE:

```text
overall best: Guarded SNR-MoE, 0.5604
very low SNR <= -12 best: Low-SNR shrinkage expert, 0.1375
low SNR <= -6 best: Low-SNR shrinkage expert, 0.2434
mid SNR -4..2 best: I/Q + A/P fusion, 0.7073
high SNR >= 4 best: I/Q + A/P fusion, 0.8039
```

Current honest conclusion:

```text
CNN models outperform traditional baselines. Guarded SNR-MoE is the current
best overall method and successfully improves low-SNR accuracy. I/Q + A/P
fusion remains strongest at mid/high SNR. Very-low-SNR AMC remains difficult
but is improved compared with earlier baselines.
```

## 7. Important Interpretation Rules

Do not claim:

```text
The first low-SNR improvement improves robustness.
```

Because it did not.

Correct claim:

```text
The first low-SNR weighted/augmented attempt did not improve over the CNN
baseline, indicating that low-SNR robustness is nontrivial and requires more
careful strategy design.
```

Strong current claim:

```text
CNN baseline outperforms traditional handcrafted-feature baselines on RadioML
2016.10A, especially at medium and high SNR levels.
```

Stronger current claim:

```text
A residual 1D CNN provides a modest but meaningful structural improvement over
the stronger CNN baseline, improving overall accuracy from 0.5169 to 0.5310 and
mid-SNR accuracy from 0.6453 to 0.6882.
```

Strongest current claim:

```text
Inspired by mixture-of-experts AMC, residual shrinkage denoising, multi-scale
attention, and multi-representation fusion, Guarded SNR-MoE improves overall
accuracy to 0.5604 and low-SNR accuracy to 0.2434 while preserving the strongest
mid/high-SNR performance.
```

## 8. Key Figures

Important figures already generated:

```text
reports/figures/radioml_traditional_accuracy_by_snr.png
reports/figures/radioml_traditional_confusion_matrix_knn_k15_subset.png
reports/figures/cnn_baseline_quick_accuracy_by_snr.png
reports/figures/cnn_baseline_quick_confusion_matrix.png
reports/figures/cnn_variant_comparison_accuracy_by_snr.png
reports/figures/rescnn_baseline_accuracy_by_snr.png
reports/figures/rescnn_baseline_confusion_matrix.png
reports/figures/snr_aware_model_selection_grouped_metrics.png
reports/figures/snr_hard_routing_quick_rescnn_accuracy_by_snr.png
reports/figures/iq_ap_fusion_accuracy_by_snr.png
reports/figures/low_snr_shrinkage_msnet_accuracy_by_snr.png
reports/figures/guarded_snr_moe_shrinkage_iqap_accuracy_by_snr.png
```

Optional GPU long-run package:

```text
scripts/24_guarded_snr_moe_low_ensemble.py
scripts/25_gpu_low_snr_ensemble_runner.py
docs/17_gpu_overnight_low_snr_ensemble.md
```

## 9. Environment Notes

Current Python:

```text
Python 3.14.5
```

PyTorch:

```text
torch 2.12.1+cpu
```

Current training is CPU-based. Longer CNN training may take time.
