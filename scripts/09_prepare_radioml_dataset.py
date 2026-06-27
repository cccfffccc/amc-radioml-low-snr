from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from amc.radioml import find_radioml_file, load_radioml_dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a"
OUTPUT_DATA = PROCESSED_DIR / "radioml2016_10a_dataset.npz"
OUTPUT_LABELS = PROCESSED_DIR / "label_mapping.json"


def main() -> None:
    dataset_path = find_radioml_file(PROJECT_ROOT)
    if dataset_path is None:
        raise FileNotFoundError(
            "RadioML file not found. Expected data/raw/radioml2016_10a/RML2016.10a_dict.pkl"
        )

    print(f"Loading raw dataset: {dataset_path}")
    raw_data = load_radioml_dict(dataset_path)

    classes = sorted({key[0] for key in raw_data})
    snr_values = sorted({int(key[1]) for key in raw_data})
    class_to_index = {class_name: index for index, class_name in enumerate(classes)}

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    snr_parts: list[np.ndarray] = []

    for class_name in classes:
        for snr_db in snr_values:
            key = (class_name, snr_db)
            if key not in raw_data:
                continue

            examples = raw_data[key].astype(np.float32, copy=False)
            if examples.ndim != 3 or examples.shape[1] != 2:
                raise ValueError(f"Unexpected shape for {key}: {examples.shape}")

            x_parts.append(examples)
            y_parts.append(np.full(examples.shape[0], class_to_index[class_name], dtype=np.int64))
            snr_parts.append(np.full(examples.shape[0], snr_db, dtype=np.int64))

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    snr = np.concatenate(snr_parts, axis=0)

    rng = np.random.default_rng(42)
    order = rng.permutation(len(y))
    x = x[order]
    y = y[order]
    snr = snr[order]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_DATA,
        x=x,
        y=y,
        snr=snr,
        classes=np.array(classes),
        snr_values=np.array(snr_values, dtype=np.int64),
        random_seed=np.array(42, dtype=np.int64),
    )

    label_payload = {
        "classes": classes,
        "class_to_index": class_to_index,
        "index_to_class": {str(index): class_name for class_name, index in class_to_index.items()},
        "snr_values_db": snr_values,
        "num_examples": int(len(y)),
        "x_shape": list(x.shape),
        "y_shape": list(y.shape),
        "snr_shape": list(snr.shape),
    }
    with OUTPUT_LABELS.open("w", encoding="utf-8") as f:
        json.dump(label_payload, f, indent=2)

    print("Processed RadioML dataset saved.")
    print(f"  Data:   {OUTPUT_DATA}")
    print(f"  Labels: {OUTPUT_LABELS}")
    print()
    print(f"x shape: {x.shape}")
    print(f"y shape: {y.shape}")
    print(f"snr shape: {snr.shape}")
    print(f"classes: {', '.join(classes)}")
    print(f"SNR values: {snr_values}")


if __name__ == "__main__":
    main()

