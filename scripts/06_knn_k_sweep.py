from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from amc.synthetic_iq import extract_simple_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_iq_dataset.npz"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
RESULT_CSV = EXPERIMENT_DIR / "stage2_knn_k_sweep_results.csv"
K_VALUES = (1, 3, 5, 7, 11, 15, 21)


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run scripts/01_generate_synthetic_iq.py first."
        )
    data = np.load(DATA_PATH, allow_pickle=True)
    return data["x"], data["y"], data["snr"], data["classes"]


def train_test_split(
    x: np.ndarray, y: np.ndarray, snr: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    split = int(0.8 * len(indices))
    train_idx = indices[:split]
    test_idx = indices[split:]
    return x[train_idx], y[train_idx], snr[train_idx], x[test_idx], y[test_idx], snr[test_idx]


def standardize(train_features: np.ndarray, test_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0, keepdims=True)
    std = train_features.std(axis=0, keepdims=True) + 1e-8
    return (train_features - mean) / std, (test_features - mean) / std


def predict_knn(
    train_features: np.ndarray, train_y: np.ndarray, test_features: np.ndarray, k: int
) -> np.ndarray:
    labels = np.unique(train_y)
    predictions: list[int] = []

    for sample in test_features:
        distances = np.sum((train_features - sample) ** 2, axis=1)
        neighbor_idx = np.argpartition(distances, k)[:k]
        neighbor_labels = train_y[neighbor_idx]
        counts = np.array([np.sum(neighbor_labels == label) for label in labels])
        predictions.append(int(labels[np.argmax(counts)]))

    return np.array(predictions, dtype=np.int64)


def accuracy_by_snr(y_true: np.ndarray, y_pred: np.ndarray, snr: np.ndarray) -> dict[int, float]:
    scores = {}
    for snr_value in sorted(np.unique(snr)):
        mask = snr == snr_value
        scores[int(snr_value)] = float(np.mean(y_pred[mask] == y_true[mask]))
    return scores


def plot_overall_accuracy(k_values: list[int], overall_scores: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.plot(k_values, overall_scores, marker="o", linewidth=1.8)
    ax.set_title("KNN Hyperparameter Sweep: Overall Accuracy")
    ax.set_xlabel("k")
    ax.set_ylabel("Overall accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output = FIGURE_DIR / "knn_k_sweep_overall_accuracy.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def plot_snr_accuracy(k_to_snr_scores: dict[int, dict[int, float]]) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for k, snr_scores in k_to_snr_scores.items():
        snr_values = sorted(snr_scores)
        accuracies = [snr_scores[value] for value in snr_values]
        ax.plot(snr_values, accuracies, marker="o", linewidth=1.5, label=f"k={k}")

    ax.set_title("KNN Hyperparameter Sweep: Accuracy by SNR")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    output = FIGURE_DIR / "knn_k_sweep_accuracy_by_snr.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def write_results_csv(rows: list[dict[str, str]]) -> None:
    with RESULT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "metric", "snr_db", "value"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {RESULT_CSV}")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    x, y, snr, _classes = load_dataset()
    train_x, train_y, _train_snr, test_x, test_y, test_snr = train_test_split(x, y, snr)

    train_features = extract_simple_features(train_x)
    test_features = extract_simple_features(test_x)
    train_features, test_features = standardize(train_features, test_features)

    overall_scores: list[float] = []
    k_to_snr_scores: dict[int, dict[int, float]] = {}
    csv_rows: list[dict[str, str]] = []

    print("KNN k sweep results")
    print("=" * 40)

    best_k = -1
    best_accuracy = -1.0

    for k in K_VALUES:
        predictions = predict_knn(train_features, train_y, test_features, k)
        overall = float(np.mean(predictions == test_y))
        snr_scores = accuracy_by_snr(test_y, predictions, test_snr)

        overall_scores.append(overall)
        k_to_snr_scores[k] = snr_scores

        if overall > best_accuracy:
            best_accuracy = overall
            best_k = k

        print(f"\nk={k}")
        print(f"  Overall accuracy: {overall:.4f}")
        print("  Accuracy by SNR:")
        for snr_value, score in snr_scores.items():
            print(f"    {snr_value:>3} dB: {score:.4f}")

        csv_rows.append(
            {
                "k": str(k),
                "metric": "overall_accuracy",
                "snr_db": "all",
                "value": f"{overall:.6f}",
            }
        )
        for snr_value, score in snr_scores.items():
            csv_rows.append(
                {
                    "k": str(k),
                    "metric": "accuracy_by_snr",
                    "snr_db": str(snr_value),
                    "value": f"{score:.6f}",
                }
            )

    plot_overall_accuracy(list(K_VALUES), overall_scores)
    plot_snr_accuracy(k_to_snr_scores)
    write_results_csv(csv_rows)

    print("\nBest k:")
    print(f"  k={best_k}, overall accuracy={best_accuracy:.4f}")


if __name__ == "__main__":
    main()

