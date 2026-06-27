from pathlib import Path

import numpy as np

from amc.synthetic_iq import extract_simple_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_iq_dataset.npz"


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True) + 1e-8
    return (train_x - mean) / std, (test_x - mean) / std


def train_nearest_centroid(features: np.ndarray, labels: np.ndarray) -> dict[int, np.ndarray]:
    centroids = {}
    for label in np.unique(labels):
        centroids[int(label)] = features[labels == label].mean(axis=0)
    return centroids


def predict_nearest_centroid(features: np.ndarray, centroids: dict[int, np.ndarray]) -> np.ndarray:
    labels = sorted(centroids)
    centroid_matrix = np.stack([centroids[label] for label in labels], axis=0)
    distances = ((features[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argmin(distances, axis=1)
    return np.array([labels[index] for index in nearest], dtype=np.int64)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label, pred_label] += 1
    return matrix


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run scripts/01_generate_synthetic_iq.py first."
        )

    data = np.load(DATA_PATH, allow_pickle=True)
    x = data["x"]
    y = data["y"]
    snr = data["snr"]
    classes = data["classes"]

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(y))
    split = int(0.8 * len(indices))
    train_idx = indices[:split]
    test_idx = indices[split:]

    train_features = extract_simple_features(x[train_idx])
    test_features = extract_simple_features(x[test_idx])
    train_features, test_features = standardize(train_features, test_features)

    centroids = train_nearest_centroid(train_features, y[train_idx])
    y_pred = predict_nearest_centroid(test_features, centroids)

    overall_accuracy = float(np.mean(y_pred == y[test_idx]))
    print(f"Overall accuracy: {overall_accuracy:.4f}")
    print()

    print("Accuracy by SNR:")
    for snr_value in sorted(np.unique(snr[test_idx])):
        mask = snr[test_idx] == snr_value
        acc = float(np.mean(y_pred[mask] == y[test_idx][mask]))
        print(f"  {snr_value:>3} dB: {acc:.4f}  ({mask.sum()} samples)")
    print()

    cm = confusion_matrix(y[test_idx], y_pred, len(classes))
    print("Confusion matrix:")
    print("Rows=true, columns=predicted")
    print("        " + "  ".join(f"{name:>6}" for name in classes))
    for row_index, class_name in enumerate(classes):
        counts = "  ".join(f"{value:6d}" for value in cm[row_index])
        print(f"{class_name:>6}  {counts}")


if __name__ == "__main__":
    main()

