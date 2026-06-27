from __future__ import annotations

from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a"
DATA_PATH = DATA_DIR / "radioml2016_10a_dataset.npz"
SPLIT_PATH = DATA_DIR / "splits_seed42.npz"


def print_class_counts(name: str, indices: np.ndarray, y: np.ndarray, classes: np.ndarray) -> None:
    print(f"{name} class counts:")
    for class_index, class_name in enumerate(classes):
        count = int(np.sum(y[indices] == class_index))
        print(f"  {class_index:>2} {class_name:>7}: {count}")
    print()


def print_snr_counts(name: str, indices: np.ndarray, snr: np.ndarray, snr_values: np.ndarray) -> None:
    print(f"{name} SNR counts:")
    for snr_value in snr_values:
        count = int(np.sum(snr[indices] == snr_value))
        print(f"  {int(snr_value):>3} dB: {count}")
    print()


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Split file not found: {SPLIT_PATH}. Run scripts/11_create_radioml_splits.py first."
        )

    data = np.load(DATA_PATH, allow_pickle=True)
    splits = np.load(SPLIT_PATH)

    y = data["y"]
    snr = data["snr"]
    classes = data["classes"]
    snr_values = data["snr_values"]
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    all_indices = np.concatenate([train_idx, val_idx, test_idx])
    unique_count = len(np.unique(all_indices))

    print("RadioML split check")
    print("=" * 40)
    print(f"Train size: {len(train_idx)}")
    print(f"Val size:   {len(val_idx)}")
    print(f"Test size:  {len(test_idx)}")
    print(f"Total split indices: {len(all_indices)}")
    print(f"Unique split indices: {unique_count}")
    print(f"Dataset size: {len(y)}")
    print()

    if unique_count != len(y) or len(all_indices) != len(y):
        raise ValueError("Split indices do not cover the dataset exactly once.")

    print_class_counts("Train", train_idx, y, classes)
    print_class_counts("Val", val_idx, y, classes)
    print_class_counts("Test", test_idx, y, classes)
    print_snr_counts("Train", train_idx, snr, snr_values)
    print_snr_counts("Val", val_idx, snr, snr_values)
    print_snr_counts("Test", test_idx, snr, snr_values)


if __name__ == "__main__":
    main()

