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


def plot_constellations(x: np.ndarray, y: np.ndarray, snr: np.ndarray, classes: np.ndarray) -> None:
    selected_snr = 12
    fig, axes = plt.subplots(1, len(classes), figsize=(12, 3.5), sharex=True, sharey=True)

    for class_index, class_name in enumerate(classes):
        idx = np.where((y == class_index) & (snr == selected_snr))[0][0]
        i_values = x[idx, 0, :]
        q_values = x[idx, 1, :]

        axes[class_index].scatter(i_values, q_values, s=12, alpha=0.7)
        axes[class_index].set_title(f"{class_name}, SNR={selected_snr} dB")
        axes[class_index].set_xlabel("I")
        axes[class_index].grid(True, alpha=0.3)

    axes[0].set_ylabel("Q")
    fig.suptitle("Synthetic I/Q Constellations")
    fig.tight_layout()
    output = FIGURE_DIR / "synthetic_constellations_snr12.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def plot_waveform(x: np.ndarray, y: np.ndarray, snr: np.ndarray, classes: np.ndarray) -> None:
    selected_class = "QPSK"
    selected_snr = 8
    class_index = int(np.where(classes == selected_class)[0][0])
    idx = np.where((y == class_index) & (snr == selected_snr))[0][0]

    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(x[idx, 0, :], label="I", linewidth=1.4)
    ax.plot(x[idx, 1, :], label="Q", linewidth=1.4)
    ax.set_title(f"{selected_class} I/Q Waveform, SNR={selected_snr} dB")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output = FIGURE_DIR / "synthetic_qpsk_waveform_snr8.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def main() -> None:
    x, y, snr, classes = load_dataset()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_constellations(x, y, snr, classes)
    plot_waveform(x, y, snr, classes)


if __name__ == "__main__":
    main()

