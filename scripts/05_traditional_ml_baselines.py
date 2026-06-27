from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from amc.synthetic_iq import extract_simple_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_iq_dataset.npz"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
RESULT_CSV = EXPERIMENT_DIR / "stage2_traditional_ml_results.csv"


@dataclass
class DatasetSplit:
    train_x: np.ndarray
    train_y: np.ndarray
    train_snr: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    test_snr: np.ndarray
    classes: np.ndarray


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run scripts/01_generate_synthetic_iq.py first."
        )
    data = np.load(DATA_PATH, allow_pickle=True)
    return data["x"], data["y"], data["snr"], data["classes"]


def train_test_split(
    x: np.ndarray, y: np.ndarray, snr: np.ndarray, classes: np.ndarray, seed: int = 42
) -> DatasetSplit:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    split = int(0.8 * len(indices))
    train_idx = indices[:split]
    test_idx = indices[split:]
    return DatasetSplit(
        train_x=x[train_idx],
        train_y=y[train_idx],
        train_snr=snr[train_idx],
        test_x=x[test_idx],
        test_y=y[test_idx],
        test_snr=snr[test_idx],
        classes=classes,
    )


def standardize(train_features: np.ndarray, test_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0, keepdims=True)
    std = train_features.std(axis=0, keepdims=True) + 1e-8
    return (train_features - mean) / std, (test_features - mean) / std


def predict_nearest_centroid(
    train_features: np.ndarray, train_y: np.ndarray, test_features: np.ndarray
) -> np.ndarray:
    labels = sorted(np.unique(train_y))
    centroids = np.stack([train_features[train_y == label].mean(axis=0) for label in labels], axis=0)
    distances = ((test_features[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argmin(distances, axis=1)
    return np.array([labels[index] for index in nearest], dtype=np.int64)


def predict_knn(
    train_features: np.ndarray, train_y: np.ndarray, test_features: np.ndarray, k: int = 5
) -> np.ndarray:
    predictions: list[int] = []
    labels = np.unique(train_y)

    for sample in test_features:
        distances = np.sum((train_features - sample) ** 2, axis=1)
        neighbor_idx = np.argpartition(distances, k)[:k]
        neighbor_labels = train_y[neighbor_idx]
        counts = np.array([np.sum(neighbor_labels == label) for label in labels])
        predictions.append(int(labels[np.argmax(counts)]))

    return np.array(predictions, dtype=np.int64)


def predict_gaussian_naive_bayes(
    train_features: np.ndarray, train_y: np.ndarray, test_features: np.ndarray
) -> np.ndarray:
    labels = sorted(np.unique(train_y))
    means = []
    variances = []
    log_priors = []

    for label in labels:
        class_features = train_features[train_y == label]
        means.append(class_features.mean(axis=0))
        variances.append(class_features.var(axis=0) + 1e-6)
        log_priors.append(np.log(len(class_features) / len(train_y)))

    means_array = np.stack(means, axis=0)
    variances_array = np.stack(variances, axis=0)
    log_priors_array = np.array(log_priors)

    log_probs = []
    for sample in test_features:
        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi * variances_array) + ((sample - means_array) ** 2) / variances_array,
            axis=1,
        )
        log_probs.append(log_priors_array + log_likelihood)

    best = np.argmax(np.stack(log_probs, axis=0), axis=1)
    return np.array([labels[index] for index in best], dtype=np.int64)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def accuracy_by_snr(y_true: np.ndarray, y_pred: np.ndarray, snr: np.ndarray) -> dict[int, float]:
    result = {}
    for snr_value in sorted(np.unique(snr)):
        mask = snr == snr_value
        result[int(snr_value)] = float(np.mean(y_pred[mask] == y_true[mask]))
    return result


def plot_accuracy_by_snr(results: dict[str, dict[int, float]]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for model_name, snr_scores in results.items():
        snr_values = sorted(snr_scores)
        accuracies = [snr_scores[value] for value in snr_values]
        ax.plot(snr_values, accuracies, marker="o", linewidth=1.8, label=model_name)

    ax.set_title("Traditional ML Baselines: Accuracy by SNR")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output = FIGURE_DIR / "traditional_ml_accuracy_by_snr.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def plot_confusion_matrix(matrix: np.ndarray, classes: np.ndarray, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title(f"Confusion Matrix: {model_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(classes)), labels=classes)
    ax.set_yticks(np.arange(len(classes)), labels=classes)

    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_").replace("=", "")
    output = FIGURE_DIR / f"traditional_ml_confusion_matrix_{safe_name}.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def write_results_csv(rows: list[dict[str, str]]) -> None:
    fieldnames = ["model", "metric", "snr_db", "value"]
    with RESULT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {RESULT_CSV}")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    x, y, snr, classes = load_dataset()
    split = train_test_split(x, y, snr, classes)

    train_features = extract_simple_features(split.train_x)
    test_features = extract_simple_features(split.test_x)
    train_features, test_features = standardize(train_features, test_features)

    model_predictions = {
        "Nearest Centroid": predict_nearest_centroid(train_features, split.train_y, test_features),
        "KNN k=5": predict_knn(train_features, split.train_y, test_features, k=5),
        "Gaussian NB": predict_gaussian_naive_bayes(train_features, split.train_y, test_features),
    }

    all_snr_results: dict[str, dict[int, float]] = {}
    csv_rows: list[dict[str, str]] = []

    print("Traditional ML baseline results")
    print("=" * 40)

    best_model_name = ""
    best_accuracy = -1.0
    best_matrix: np.ndarray | None = None

    for model_name, predictions in model_predictions.items():
        overall_accuracy = float(np.mean(predictions == split.test_y))
        snr_scores = accuracy_by_snr(split.test_y, predictions, split.test_snr)
        all_snr_results[model_name] = snr_scores
        matrix = confusion_matrix(split.test_y, predictions, len(classes))

        if overall_accuracy > best_accuracy:
            best_accuracy = overall_accuracy
            best_model_name = model_name
            best_matrix = matrix

        print(f"\n{model_name}")
        print(f"  Overall accuracy: {overall_accuracy:.4f}")
        print("  Accuracy by SNR:")
        for snr_value, score in snr_scores.items():
            print(f"    {snr_value:>3} dB: {score:.4f}")

        csv_rows.append(
            {
                "model": model_name,
                "metric": "overall_accuracy",
                "snr_db": "all",
                "value": f"{overall_accuracy:.6f}",
            }
        )
        for snr_value, score in snr_scores.items():
            csv_rows.append(
                {
                    "model": model_name,
                    "metric": "accuracy_by_snr",
                    "snr_db": str(snr_value),
                    "value": f"{score:.6f}",
                }
            )

    plot_accuracy_by_snr(all_snr_results)
    if best_matrix is not None:
        plot_confusion_matrix(best_matrix, classes, best_model_name)
    write_results_csv(csv_rows)

    print("\nBest model:")
    print(f"  {best_model_name}: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()

