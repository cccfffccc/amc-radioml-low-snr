from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a"
DATA_PATH = DATA_DIR / "radioml2016_10a_dataset.npz"
SPLIT_PATH = DATA_DIR / "splits_seed42.npz"
SPLIT_SUMMARY = DATA_DIR / "splits_seed42_summary.json"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}. Run scripts/09_prepare_radioml_dataset.py first."
        )

    data = np.load(DATA_PATH, allow_pickle=True)
    y = data["y"]
    snr = data["snr"]
    classes = data["classes"]
    snr_values = data["snr_values"]

    rng = np.random.default_rng(42)

    train_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []
    test_indices: list[np.ndarray] = []
    group_summary: list[dict[str, int | str]] = []

    for class_index, class_name in enumerate(classes):
        for snr_value in snr_values:
            group_idx = np.where((y == class_index) & (snr == snr_value))[0]
            group_idx = rng.permutation(group_idx)

            n_total = len(group_idx)
            n_train = int(round(0.70 * n_total))
            n_val = int(round(0.15 * n_total))
            n_test = n_total - n_train - n_val

            train_indices.append(group_idx[:n_train])
            val_indices.append(group_idx[n_train : n_train + n_val])
            test_indices.append(group_idx[n_train + n_val :])

            group_summary.append(
                {
                    "class_index": int(class_index),
                    "class_name": str(class_name),
                    "snr_db": int(snr_value),
                    "total": int(n_total),
                    "train": int(n_train),
                    "val": int(n_val),
                    "test": int(n_test),
                }
            )

    train_idx = rng.permutation(np.concatenate(train_indices))
    val_idx = rng.permutation(np.concatenate(val_indices))
    test_idx = rng.permutation(np.concatenate(test_indices))

    np.savez_compressed(
        SPLIT_PATH,
        train_idx=train_idx.astype(np.int64),
        val_idx=val_idx.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
        random_seed=np.array(42, dtype=np.int64),
    )

    summary = {
        "split_strategy": "stratified_by_class_and_snr",
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "random_seed": 42,
        "num_examples": int(len(y)),
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "num_classes": int(len(classes)),
        "num_snr_values": int(len(snr_values)),
        "group_summary": group_summary,
    }
    with SPLIT_SUMMARY.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("RadioML split saved.")
    print(f"  Split file:   {SPLIT_PATH}")
    print(f"  Summary file: {SPLIT_SUMMARY}")
    print()
    print(f"Train size: {len(train_idx)}")
    print(f"Val size:   {len(val_idx)}")
    print(f"Test size:  {len(test_idx)}")


if __name__ == "__main__":
    main()

