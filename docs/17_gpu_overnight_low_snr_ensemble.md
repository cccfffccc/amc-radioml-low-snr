# GPU Overnight Low-SNR Ensemble Run / 4080 长时间低 SNR 集成实验

## 1. Purpose

This run is designed for a powerful GPU laptop such as an RTX 4080 machine.

Goal:

```text
Train multiple low-SNR shrinkage experts with different random seeds, ensemble
them, and check whether repeated training improves low-SNR accuracy while the
Guarded SNR-MoE keeps mid/high-SNR performance.
```

This is a reliable experiment because:

- It does not change the mid/high-SNR expert.
- It only experiments with the low-SNR expert.
- Each low expert is evaluated individually.
- Ensemble sizes are evaluated automatically.
- Logs and JSON summaries are saved.
- Existing checkpoints are skipped unless `--force` is used.

## 2. Before Running

Copy the whole project folder to the GPU laptop:

```text
D:\CodexProjects\amc-radioml-project
```

Make sure these files exist:

```text
data/processed/radioml2016_10a/radioml2016_10a_dataset.npz
data/processed/radioml2016_10a/splits_seed42.npz
models/iq_ap_fusion.pt
```

The GPU laptop needs a CUDA-enabled PyTorch environment.

Quick check:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected:

```text
True
NVIDIA GeForce RTX 4080 ...
```

## 3. Recommended Overnight Command

```powershell
cd D:\CodexProjects\amc-radioml-project
python scripts\25_gpu_low_snr_ensemble_runner.py --seeds 42-51 --ensemble-sizes 1,3,5,10 --epochs 30 --batch-size 512 --max-train-per-group 700 --run-prefix low_snr_shrinkage_msnet_gpu
```

Meaning:

- Train 10 low-SNR experts: seeds `42` through `51`.
- Use up to all low-SNR training samples per `(class, SNR)` group.
- Train each expert for 30 epochs.
- Evaluate ensemble sizes 1, 3, 5, and 10.
- Keep the high-SNR expert fixed as `iq_ap_fusion`.

## 4. Safer First Test

Before running overnight, do a short smoke test:

```powershell
python scripts\25_gpu_low_snr_ensemble_runner.py --seeds 42-43 --ensemble-sizes 1,2 --epochs 2 --batch-size 512 --max-train-per-group 100 --run-prefix smoke_low_snr_gpu
```

If this finishes and reports CUDA correctly, run the overnight command.

## 5. Resume Behavior

If the run is interrupted, just run the same command again.

The runner skips existing checkpoints:

```text
models/low_snr_shrinkage_msnet_gpu_s42.pt
models/low_snr_shrinkage_msnet_gpu_s43.pt
...
```

Use `--force` only if you intentionally want to retrain everything.

## 6. Outputs

Training checkpoints:

```text
models/low_snr_shrinkage_msnet_gpu_s42.pt
models/low_snr_shrinkage_msnet_gpu_s43.pt
...
```

Individual metrics:

```text
experiments/low_snr_shrinkage_msnet_gpu_s42_metrics.json
experiments/low_snr_shrinkage_msnet_gpu_s43_metrics.json
...
```

Ensemble metrics:

```text
experiments/guarded_snr_moe_low_snr_shrinkage_msnet_gpu_ens1_metrics.json
experiments/guarded_snr_moe_low_snr_shrinkage_msnet_gpu_ens3_metrics.json
experiments/guarded_snr_moe_low_snr_shrinkage_msnet_gpu_ens5_metrics.json
experiments/guarded_snr_moe_low_snr_shrinkage_msnet_gpu_ens10_metrics.json
```

Run logs and summary:

```text
experiments/gpu_runs/<timestamp>/
  train_*.log
  eval_*.log
  summary.json
```

## 7. How To Judge Success

Current baseline:

```text
Guarded SNR-MoE low-SNR <= -6: 0.2434
Guarded SNR-MoE overall:       0.5604
Mid/high SNR:                  0.7073 / 0.8039
```

Successful ensemble:

```text
low-SNR <= -6 > 0.2434
overall > 0.5604
mid-SNR approximately unchanged around 0.7073
high-SNR approximately unchanged around 0.8039
```

If low-SNR improves but overall does not, it may still be useful if the project
emphasizes low-SNR robustness.

If low-SNR does not improve, the conclusion is also valuable:

```text
Multi-seed ensembling did not outperform the best single low-SNR shrinkage
expert under the current setting.
```

## 8. Optional Longer Run

If the overnight run improves results, try a longer version:

```powershell
python scripts\25_gpu_low_snr_ensemble_runner.py --seeds 42-61 --ensemble-sizes 1,3,5,10,20 --epochs 40 --batch-size 512 --max-train-per-group 700 --run-prefix low_snr_shrinkage_msnet_gpu40
```

This is only worth doing if the 10-model ensemble shows a real gain.
