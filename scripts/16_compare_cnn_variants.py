from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


RUNS = {
    "CNN baseline": "cnn_baseline_quick_metrics.json",
    "Low-SNR weighted + aug": "cnn_low_snr_aug_quick_metrics.json",
    "Low-SNR weighted": "cnn_low_snr_weighted_quick_metrics.json",
}


def load_scores(filename: str) -> dict[int, float]:
    path = EXPERIMENT_DIR / filename
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): float(v) for k, v in data["accuracy_by_snr"].items()}


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))

    for label, filename in RUNS.items():
        scores = load_scores(filename)
        snr_values = sorted(scores)
        ax.plot(snr_values, [scores[snr] for snr in snr_values], marker="o", linewidth=1.8, label=label)

    ax.set_title("CNN Variant Comparison: Accuracy by SNR")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output = FIGURE_DIR / "cnn_variant_comparison_accuracy_by_snr.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()

