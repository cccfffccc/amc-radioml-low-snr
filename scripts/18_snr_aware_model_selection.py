from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
OUTPUT_CSV = EXPERIMENT_DIR / "snr_aware_model_selection.csv"
OUTPUT_JSON = EXPERIMENT_DIR / "snr_aware_model_selection.json"


RUNS = {
    "cnn_baseline_quick": "CNN quick",
    "cnn_baseline_stronger": "CNN stronger",
    "cnn_low_snr_aug_quick": "Low-SNR weighted + aug",
    "cnn_low_snr_weighted_quick": "Low-SNR weighted",
    "cnn_curriculum_snr": "SNR curriculum",
    "rescnn_baseline": "ResCNN baseline",
    "snr_hard_routing_quick_rescnn": "SNR hard routing",
    "iq_ap_fusion": "I/Q + A/P fusion",
    "low_snr_shrinkage_msnet": "Low-SNR shrinkage expert",
    "guarded_snr_moe_shrinkage_iqap": "Guarded SNR-MoE",
}


def load_metrics(run_name: str) -> dict:
    path = EXPERIMENT_DIR / f"{run_name}_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def grouped_accuracy(scores: dict[int, float], lower: int | None = None, upper: int | None = None) -> float:
    selected = []
    for snr_value, score in scores.items():
        if lower is not None and snr_value < lower:
            continue
        if upper is not None and snr_value > upper:
            continue
        selected.append(score)
    return float(np.mean(selected))


def summarize_run(run_name: str, display_name: str) -> dict[str, float | str]:
    metrics = load_metrics(run_name)
    scores = {int(k): float(v) for k, v in metrics["accuracy_by_snr"].items()}
    return {
        "run_name": run_name,
        "display_name": display_name,
        "overall": float(metrics["test_acc"]),
        "very_low_snr_le_minus12": grouped_accuracy(scores, upper=-12),
        "low_snr_le_minus6": grouped_accuracy(scores, upper=-6),
        "mid_snr_minus4_to_2": grouped_accuracy(scores, lower=-4, upper=2),
        "high_snr_ge_4": grouped_accuracy(scores, lower=4),
        "snr_0": scores[0],
        "snr_18": scores[18],
    }


def write_outputs(rows: list[dict[str, float | str]]) -> None:
    fieldnames = [
        "run_name",
        "display_name",
        "overall",
        "very_low_snr_le_minus12",
        "low_snr_le_minus6",
        "mid_snr_minus4_to_2",
        "high_snr_ge_4",
        "snr_0",
        "snr_18",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    best_by_metric = {}
    for metric in fieldnames[2:]:
        best = max(rows, key=lambda row: float(row[metric]))
        best_by_metric[metric] = {
            "run_name": best["run_name"],
            "display_name": best["display_name"],
            "value": best[metric],
        }

    payload = {"rows": rows, "best_by_metric": best_by_metric}
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def plot_grouped_bars(rows: list[dict[str, float | str]]) -> None:
    metrics = [
        ("overall", "Overall"),
        ("low_snr_le_minus6", "Low SNR <= -6"),
        ("mid_snr_minus4_to_2", "Mid SNR -4..2"),
        ("high_snr_ge_4", "High SNR >= 4"),
    ]
    labels = [str(row["display_name"]) for row in rows]
    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    for offset, (metric, metric_label) in enumerate(metrics):
        values = [float(row[metric]) for row in rows]
        ax.bar(x + (offset - 1.5) * width, values, width=width, label=metric_label)

    ax.set_title("SNR-Aware CNN Model Selection")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x, labels=labels, rotation=20, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output = FIGURE_DIR / "snr_aware_model_selection_grouped_metrics.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows = [summarize_run(run_name, display_name) for run_name, display_name in RUNS.items()]
    write_outputs(rows)
    plot_grouped_bars(rows)

    print("SNR-aware model selection")
    print("=" * 50)
    for row in rows:
        print(
            f"{row['display_name']:<24} "
            f"overall={float(row['overall']):.4f} "
            f"low<=-6={float(row['low_snr_le_minus6']):.4f} "
            f"mid={float(row['mid_snr_minus4_to_2']):.4f} "
            f"high>=4={float(row['high_snr_ge_4']):.4f}"
        )

    payload = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    print()
    print("Best by metric:")
    for metric, best in payload["best_by_metric"].items():
        print(f"  {metric}: {best['display_name']} ({best['value']:.4f})")
    print()
    print(f"Saved CSV:  {OUTPUT_CSV}")
    print(f"Saved JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
