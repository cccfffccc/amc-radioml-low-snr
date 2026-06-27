from __future__ import annotations

from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a" / "radioml2016_10a_dataset.npz"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}. Run scripts/09_prepare_radioml_dataset.py first."
        )

    data = np.load(DATA_PATH, allow_pickle=True)
    x = data["x"]
    y = data["y"]
    snr = data["snr"]
    classes = data["classes"]
    snr_values = data["snr_values"]

    print("Processed RadioML dataset check")
    print("=" * 40)
    print(f"x shape: {x.shape}, dtype={x.dtype}")
    print(f"y shape: {y.shape}, dtype={y.dtype}")
    print(f"snr shape: {snr.shape}, dtype={snr.dtype}")
    print(f"classes ({len(classes)}): {', '.join(classes)}")
    print(f"SNR values ({len(snr_values)}): {snr_values.tolist()}")
    print()

    print("Class counts:")
    for class_index, class_name in enumerate(classes):
        count = int(np.sum(y == class_index))
        print(f"  {class_index:>2} {class_name:>7}: {count}")

    print()
    print("SNR counts:")
    for snr_value in snr_values:
        count = int(np.sum(snr == snr_value))
        print(f"  {int(snr_value):>3} dB: {count}")


if __name__ == "__main__":
    main()

