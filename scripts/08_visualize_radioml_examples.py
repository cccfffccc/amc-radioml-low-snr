from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from amc.radioml import DEFAULT_RAW_DIR, find_radioml_file, get_example, load_radioml_dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def print_missing_file_message() -> None:
    raw_dir = PROJECT_ROOT / DEFAULT_RAW_DIR
    print("RadioML 2016.10A file was not found.")
    print(f"Place RML2016.10a_dict.pkl under: {raw_dir}")


def iq_from_example(example: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if example.shape[0] != 2:
        raise ValueError(f"Expected example shape (2, n), got {example.shape}")
    return example[0], example[1]


def main() -> None:
    dataset_path = find_radioml_file(PROJECT_ROOT)
    if dataset_path is None:
        print_missing_file_message()
        return

    print(f"Loading dataset: {dataset_path}")
    data = load_radioml_dict(dataset_path)

    requested_mods = ["BPSK", "QPSK", "QAM16", "QAM64"]
    available_mods = sorted({key[0] for key in data})
    selected_mods = [mod for mod in requested_mods if mod in available_mods]
    if not selected_mods:
        selected_mods = available_mods[:4]

    available_snrs = sorted({int(key[1]) for key in data})
    requested_snrs = [available_snrs[0], 0, available_snrs[-1]]
    selected_snrs = []
    for snr in requested_snrs:
        if snr in available_snrs and snr not in selected_snrs:
            selected_snrs.append(snr)

    fig, axes = plt.subplots(
        len(selected_mods),
        len(selected_snrs),
        figsize=(3.2 * len(selected_snrs), 3.0 * len(selected_mods)),
        sharex=True,
        sharey=True,
    )
    if len(selected_mods) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(selected_snrs) == 1:
        axes = np.expand_dims(axes, axis=1)

    for row, modulation in enumerate(selected_mods):
        for col, snr_db in enumerate(selected_snrs):
            ax = axes[row, col]
            if (modulation, snr_db) not in data:
                ax.axis("off")
                continue

            example = get_example(data, modulation, snr_db, index=0)
            i_values, q_values = iq_from_example(example)
            ax.scatter(i_values, q_values, s=10, alpha=0.65)
            ax.set_title(f"{modulation}, {snr_db} dB", fontsize=10)
            ax.grid(True, alpha=0.25)
            ax.set_aspect("equal", adjustable="box")
            if row == len(selected_mods) - 1:
                ax.set_xlabel("I")
            if col == 0:
                ax.set_ylabel("Q")

    fig.suptitle("RadioML 2016.10A I/Q Examples", fontsize=15)
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DIR / "radioml2016_10a_example_constellations.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()

