# Low-SNR Robust Automatic Modulation Classification

This repository contains a research-style automatic modulation classification
(AMC) project for wireless I/Q signals. The project starts from synthetic I/Q
signals and traditional machine-learning baselines, then moves to RadioML
2016.10A, CNN-based models, SNR-aware evaluation, and a guarded mixture-of-
experts strategy for low-SNR robustness.

## Highlights

- Built a complete AMC pipeline from synthetic I/Q data to RadioML 2016.10A.
- Compared handcrafted-feature baselines, CNN, ResCNN, I/Q + amplitude-phase
  fusion, and SNR-aware expert routing.
- Proposed a **Guarded SNR-MoE** strategy:
  - a residual shrinkage multi-scale expert for low-SNR samples;
  - an I/Q + amplitude-phase fusion expert for mid/high-SNR samples;
  - validation-selected SNR routing to preserve mid/high-SNR performance.
- Evaluated all models with overall accuracy, grouped SNR accuracy, accuracy-SNR
  curves, and confusion matrices.
- Documented both successful and failed ablations.

## Main Result

The final goal was not only to maximize overall accuracy, but to improve low-SNR
accuracy while preserving mid/high-SNR performance.

| Method | Overall | Very Low <= -12 dB | Low <= -6 dB | Mid -4..2 dB | High >= 4 dB |
|---|---:|---:|---:|---:|---:|
| CNN quick | 0.4936 | 0.1279 | 0.2145 | 0.5876 | 0.7256 |
| ResCNN baseline | 0.5310 | 0.1131 | 0.1871 | 0.6882 | 0.7964 |
| SNR hard routing | 0.5416 | 0.1279 | 0.2136 | 0.6882 | 0.7964 |
| I/Q + A/P fusion | 0.5308 | 0.0987 | 0.1695 | 0.7073 | 0.8039 |
| Low-SNR shrinkage expert | 0.2581 | 0.1375 | 0.2434 | 0.3209 | 0.2414 |
| **Guarded SNR-MoE** | **0.5604** | **0.1375** | **0.2434** | **0.7073** | **0.8039** |

Compared with the original CNN quick baseline, Guarded SNR-MoE improves
low-SNR accuracy from `0.2145` to `0.2434` while preserving the strongest
mid/high-SNR performance from the I/Q + A/P fusion model.

![Guarded SNR-MoE accuracy by SNR](reports/figures/key_results/guarded_snr_moe_shrinkage_iqap_accuracy_by_snr.png)

![Grouped model comparison](reports/figures/key_results/snr_aware_model_selection_grouped_metrics.png)

## Method Overview

```text
Input I/Q signal
       |
       |-- if SNR <= -6 dB --> Low-SNR residual shrinkage multi-scale expert
       |
       |-- if SNR >  -6 dB --> I/Q + amplitude-phase fusion expert
       |
       v
Predicted modulation class
```

The low-SNR expert is trained only on `SNR <= -6 dB` examples and uses residual
shrinkage blocks, multi-scale convolutions, and channel attention. The mid/high-
SNR expert fuses raw I/Q features with amplitude-phase features. The SNR
threshold is selected on the validation set, not on the test set.

## Repository Structure

```text
amc-radioml-project/
  data/
    raw/                         # not tracked; place RadioML raw files here
    processed/                   # not tracked; generated .npz files
  docs/                          # stage notes and method documentation
  experiments/                   # metrics and experiment logs
  reports/
    figures/key_results/         # selected figures tracked by Git
    final_report.md              # final report
  scripts/                       # runnable experiment scripts
  src/amc/                       # reusable signal/data utilities
```

Large data files and model checkpoints are intentionally ignored by Git. See
[DATA.md](DATA.md) for dataset preparation.

## Setup

Create an environment:

```powershell
conda env create -f environment.yml
conda activate amc-radioml
```

or install requirements manually:

```powershell
pip install -r requirements.txt
```

For GPU training, install a CUDA-enabled PyTorch build following the official
PyTorch instructions for your CUDA version.

## Data Preparation

This project uses RadioML 2016.10A. The dataset is not redistributed in this
repository. After obtaining the dataset, place it at:

```text
data/raw/radioml2016_10a/RML2016.10a_dict.pkl
```

Then run:

```powershell
python scripts\09_prepare_radioml_dataset.py
python scripts\11_create_radioml_splits.py
```

Expected processed files:

```text
data/processed/radioml2016_10a/radioml2016_10a_dataset.npz
data/processed/radioml2016_10a/splits_seed42.npz
```

## Reproducing Key Experiments

Train the final low-SNR expert:

```powershell
python scripts\22_train_low_snr_shrinkage_msnet.py --epochs 8 --max-train-per-group 500 --max-val-samples 16000 --batch-size 256 --run-name low_snr_shrinkage_msnet
```

Train the I/Q + A/P fusion expert:

```powershell
python scripts\21_train_iq_ap_fusion.py --epochs 6 --max-train-per-group 300 --max-val-samples 16000 --batch-size 256 --run-name iq_ap_fusion
```

Evaluate the final Guarded SNR-MoE:

```powershell
python scripts\23_guarded_snr_moe.py --run-name guarded_snr_moe_shrinkage_iqap
```

Regenerate grouped model comparison:

```powershell
python scripts\18_snr_aware_model_selection.py
```

## Important Scripts

| Script | Purpose |
|---|---|
| `03_nearest_centroid_baseline.py` | Synthetic nearest-centroid baseline |
| `05_traditional_ml_baselines.py` | Traditional ML baselines on synthetic data |
| `13_radioml_traditional_baselines.py` | RadioML handcrafted-feature baselines |
| `14_train_cnn_baseline.py` | CNN baseline |
| `19_train_rescnn_baseline.py` | Residual CNN baseline |
| `21_train_iq_ap_fusion.py` | I/Q + amplitude-phase fusion model |
| `22_train_low_snr_shrinkage_msnet.py` | Low-SNR residual shrinkage expert |
| `23_guarded_snr_moe.py` | Final Guarded SNR-MoE evaluation |
| `25_gpu_low_snr_ensemble_runner.py` | Optional long GPU ensemble experiment |

## Documentation

- [Final report](reports/final_report.md)
- [Guarded SNR-MoE design](docs/16_guarded_snr_moe_hybrid.md)
- [Literature-guided trials](docs/15_literature_guided_low_snr_trials.md)
- [SNR-aware model selection](docs/13_snr_aware_model_selection.md)
- [Experiment log](experiments/experiment_log.md)

## Notes on Data and Checkpoints

The following files are not tracked:

- RadioML raw data;
- processed `.npz` datasets;
- trained `.pt` checkpoints;
- GPU run logs.

This keeps the repository lightweight and avoids redistributing datasets with
external licenses.

## AI Assistance Disclosure

Parts of the implementation and documentation were developed with AI-assisted
coding support. Experiments were run, inspected, and verified by the project
author. Literature-inspired ideas are cited and discussed in the project
documents.
