# Data Preparation

This repository does not include RadioML raw or processed data files.

## Dataset

The main dataset used in this project is:

```text
RadioML 2016.10A
```

Expected raw file location:

```text
data/raw/radioml2016_10a/RML2016.10a_dict.pkl
```

The original raw dataset is not redistributed here. Please obtain it from the
official or authorized source and check its license/usage terms before use.

## Prepare Processed Data

After placing the raw file, run:

```powershell
python scripts\07_inspect_radioml.py
python scripts\09_prepare_radioml_dataset.py
python scripts\11_create_radioml_splits.py
python scripts\12_check_radioml_splits.py
```

Expected outputs:

```text
data/processed/radioml2016_10a/radioml2016_10a_dataset.npz
data/processed/radioml2016_10a/splits_seed42.npz
data/processed/radioml2016_10a/label_mapping.json
```

## Expected Dataset Summary

```text
Modulation classes: 11
SNR values: 20
Total examples: 220000
Sample shape: (2, 128)
Train / Val / Test: 154000 / 33000 / 33000
Split strategy: stratified by (class, SNR)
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

## Git Policy

The following files are intentionally ignored by Git:

```text
data/raw/*
data/processed/*
*.pkl
*.npz
*.pt
```

This keeps the repository small and avoids redistributing data or checkpoints.
