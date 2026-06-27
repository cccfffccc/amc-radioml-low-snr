from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_iq_dataset.npz"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run scripts/01_generate_synthetic_iq.py first."
        )
    data = np.load(DATA_PATH, allow_pickle=True)
    return data["x"], data["y"], data["snr"], data["classes"]


def main() -> None:
    x, y, snr, classes = load_dataset()
    snr_values = sorted(np.unique(snr))

    fig, axes = plt.subplots(
        len(classes),
        len(snr_values),
        figsize=(3.0 * len(snr_values), 3.0 * len(classes)),
        sharex=True,
        sharey=True,
    )

    for row, class_name in enumerate(classes):
        for col, snr_value in enumerate(snr_values):
            class_index = int(np.where(classes == class_name)[0][0])
            matching = np.where((y == class_index) & (snr == snr_value))[0]
            example_index = matching[0]

            i_values = x[example_index, 0, :]
            q_values = x[example_index, 1, :]

            ax = axes[row, col]
            ax.scatter(i_values, q_values, s=10, alpha=0.65)
            ax.set_title(f"{class_name}, {snr_value} dB", fontsize=10)
            ax.grid(True, alpha=0.25)
            ax.set_aspect("equal", adjustable="box")

            if row == len(classes) - 1:
                ax.set_xlabel("I")
            if col == 0:
                ax.set_ylabel("Q")

    fig.suptitle("SNR Effect on Synthetic I/Q Constellations", fontsize=16)
    fig.tight_layout()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DIR / "synthetic_snr_effect_constellations.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()

