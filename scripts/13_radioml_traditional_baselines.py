from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from amc.synthetic_iq import extract_simple_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a"
DATA_PATH = DATA_DIR / "radioml2016_10a_dataset.npz"
SPLIT_PATH = DATA_DIR / "splits_seed42.npz"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
RESULT_CSV = EXPERIMENT_DIR / "stage3_5_radioml_traditional_results.csv"


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(f"Split file not found: {SPLIT_PATH}")

    data = np.load(DATA_PATH, allow_pickle=True)
    splits = np.load(SPLIT_PATH)
    return data["x"], data["y"], data["snr"], data["classes"], splits["train_idx"], splits["test_idx"]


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


def make_balanced_knn_reference(
    train_idx: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    examples_per_group: int = 120,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for class_index in sorted(np.unique(y[train_idx])):
        for snr_value in sorted(np.unique(snr[train_idx])):
            group = train_idx[(y[train_idx] == class_index) & (snr[train_idx] == snr_value)]
            if len(group) == 0:
                continue
            n = min(examples_per_group, len(group))
            selected.append(rng.choice(group, size=n, replace=False))
    return rng.permutation(np.concatenate(selected))


def predict_knn_batched(
    train_features: np.ndarray,
    train_y: np.ndarray,
    test_features: np.ndarray,
    k: int = 15,
    batch_size: int = 256,
) -> np.ndarray:
    labels = np.unique(train_y)
    predictions: list[np.ndarray] = []

    for start in range(0, len(test_features), batch_size):
        batch = test_features[start : start + batch_size]
        distances = ((batch[:, None, :] - train_features[None, :, :]) ** 2).sum(axis=2)
        neighbor_idx = np.argpartition(distances, k, axis=1)[:, :k]
        neighbor_labels = train_y[neighbor_idx]

        batch_predictions = []
        for row in neighbor_labels:
            counts = np.array([np.sum(row == label) for label in labels])
            batch_predictions.append(int(labels[np.argmax(counts)]))
        predictions.append(np.array(batch_predictions, dtype=np.int64))

    return np.concatenate(predictions, axis=0)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def accuracy_by_snr(y_true: np.ndarray, y_pred: np.ndarray, snr: np.ndarray) -> dict[int, float]:
    scores = {}
    for snr_value in sorted(np.unique(snr)):
        mask = snr == snr_value
        scores[int(snr_value)] = float(np.mean(y_pred[mask] == y_true[mask]))
    return scores


def plot_accuracy_by_snr(results: dict[str, dict[int, float]]) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for model_name, snr_scores in results.items():
        snr_values = sorted(snr_scores)
        accuracies = [snr_scores[value] for value in snr_values]
        ax.plot(snr_values, accuracies, marker="o", linewidth=1.8, label=model_name)

    ax.set_title("RadioML Traditional Baselines: Accuracy by SNR")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output = FIGURE_DIR / "radioml_traditional_accuracy_by_snr.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def plot_confusion_matrix(matrix: np.ndarray, classes: np.ndarray, model_name: str) -> None:
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = matrix / np.maximum(row_sums, 1)

    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    im = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(f"Normalized Confusion Matrix: {model_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_").replace("=", "")
    output = FIGURE_DIR / f"radioml_traditional_confusion_matrix_{safe_name}.png"
    fig.savefig(output, dpi=180)
    print(f"Saved: {output}")


def write_results(rows: list[dict[str, str]]) -> None:
    with RESULT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "metric", "snr_db", "value"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {RESULT_CSV}")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    x, y, snr, classes, train_idx, test_idx = load_data()
    print("Extracting handcrafted features...")
    train_features = extract_simple_features(x[train_idx])
    test_features = extract_simple_features(x[test_idx])
    train_features, test_features = standardize(train_features, test_features)

    test_y = y[test_idx]
    test_snr = snr[test_idx]

    print("Preparing balanced KNN reference subset...")
    knn_ref_idx = make_balanced_knn_reference(train_idx, y, snr, examples_per_group=120)
    train_pos = {int(original_idx): pos for pos, original_idx in enumerate(train_idx)}
    knn_ref_positions = np.array([train_pos[int(index)] for index in knn_ref_idx], dtype=np.int64)

    print(f"Full train size: {len(train_idx)}")
    print(f"KNN reference size: {len(knn_ref_positions)}")
    print(f"Test size: {len(test_idx)}")

    model_predictions = {
        "Nearest Centroid": predict_nearest_centroid(train_features, y[train_idx], test_features),
        "Gaussian NB": predict_gaussian_naive_bayes(train_features, y[train_idx], test_features),
        "KNN k=15 subset": predict_knn_batched(
            train_features[knn_ref_positions],
            y[train_idx][knn_ref_positions],
            test_features,
            k=15,
            batch_size=256,
        ),
    }

    snr_results: dict[str, dict[int, float]] = {}
    rows: list[dict[str, str]] = []
    best_name = ""
    best_accuracy = -1.0
    best_matrix: np.ndarray | None = None

    print()
    print("RadioML traditional baseline results")
    print("=" * 50)
    for model_name, predictions in model_predictions.items():
        overall = float(np.mean(predictions == test_y))
        scores = accuracy_by_snr(test_y, predictions, test_snr)
        matrix = confusion_matrix(test_y, predictions, len(classes))
        snr_results[model_name] = scores

        if overall > best_accuracy:
            best_accuracy = overall
            best_name = model_name
            best_matrix = matrix

        print(f"\n{model_name}")
        print(f"  Overall accuracy: {overall:.4f}")
        print("  Accuracy by SNR:")
        for snr_value, score in scores.items():
            print(f"    {snr_value:>3} dB: {score:.4f}")

        rows.append(
            {
                "model": model_name,
                "metric": "overall_accuracy",
                "snr_db": "all",
                "value": f"{overall:.6f}",
            }
        )
        for snr_value, score in scores.items():
            rows.append(
                {
                    "model": model_name,
                    "metric": "accuracy_by_snr",
                    "snr_db": str(snr_value),
                    "value": f"{score:.6f}",
                }
            )

    plot_accuracy_by_snr(snr_results)
    if best_matrix is not None:
        plot_confusion_matrix(best_matrix, classes, best_name)
    write_results(rows)

    print()
    print("Best model:")
    print(f"  {best_name}: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()

