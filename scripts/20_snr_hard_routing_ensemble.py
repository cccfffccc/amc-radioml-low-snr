from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a"
DATA_PATH = DATA_DIR / "radioml2016_10a_dataset.npz"
SPLIT_PATH = DATA_DIR / "splits_seed42.npz"
MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


class RadioMLDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, indices: np.ndarray):
        self.x = x
        self.y = y
        self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = self.indices[item]
        return torch.from_numpy(self.x[index]).float(), torch.tensor(int(self.y[index]), dtype=torch.long)


class CNNBaseline(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class ResCNN1D(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock1D(64, kernel_size=5, dropout=0.1),
            ResidualBlock1D(64, kernel_size=5, dropout=0.1),
            nn.MaxPool1d(kernel_size=2),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock1D(128, kernel_size=5, dropout=0.15),
            ResidualBlock1D(128, kernel_size=3, dropout=0.15),
            nn.MaxPool1d(kernel_size=2),
            ResidualBlock1D(128, kernel_size=3, dropout=0.15),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.proj(x)
        x = self.stage2(x)
        return self.head(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SNR-aware hard routing between CNN and ResCNN experts.")
    parser.add_argument("--low-expert", type=str, default="cnn_baseline_quick")
    parser.add_argument("--high-expert", type=str, default="rescnn_baseline")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--run-name", type=str, default="snr_hard_routing_quick_rescnn")
    return parser.parse_args()


def load_checkpoint_model(model: nn.Module, run_name: str, device: torch.device) -> nn.Module:
    checkpoint_path = MODEL_DIR / f"{run_name}.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    labels = []
    for batch_x, batch_y in loader:
        logits = model(batch_x.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(batch_y.numpy())
    return np.concatenate(predictions), np.concatenate(labels)


def route_predictions(
    low_pred: np.ndarray,
    high_pred: np.ndarray,
    snr_values: np.ndarray,
    threshold: int,
) -> np.ndarray:
    routed = high_pred.copy()
    routed[snr_values <= threshold] = low_pred[snr_values <= threshold]
    return routed


def accuracy_by_snr(y_true: np.ndarray, y_pred: np.ndarray, snr_values: np.ndarray) -> dict[int, float]:
    scores = {}
    for snr_value in sorted(np.unique(snr_values)):
        mask = snr_values == snr_value
        scores[int(snr_value)] = float(np.mean(y_pred[mask] == y_true[mask]))
    return scores


def grouped_accuracy(scores: dict[int, float], lower: int | None = None, upper: int | None = None) -> float:
    selected = []
    for snr_value, score in scores.items():
        if lower is not None and snr_value < lower:
            continue
        if upper is not None and snr_value > upper:
            continue
        selected.append(score)
    return float(np.mean(selected))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def plot_accuracy_by_snr(scores: dict[int, float], output: Path) -> None:
    snr_values = sorted(scores)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(snr_values, [scores[snr] for snr in snr_values], marker="o", linewidth=1.8)
    ax.set_title("SNR Hard Routing: Test Accuracy by SNR")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=180)


def plot_confusion_matrix(matrix: np.ndarray, classes: np.ndarray, output: Path) -> None:
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    im = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title("SNR Hard Routing: Normalized Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH, allow_pickle=True)
    splits = np.load(SPLIT_PATH)
    x = data["x"]
    y = data["y"]
    snr = data["snr"]
    classes = data["classes"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    val_loader = DataLoader(RadioMLDataset(x, y, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(RadioMLDataset(x, y, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)

    low_expert = load_checkpoint_model(CNNBaseline(num_classes=len(classes)), args.low_expert, device)
    high_expert = load_checkpoint_model(ResCNN1D(num_classes=len(classes)), args.high_expert, device)

    print("Predicting validation set with both experts...")
    val_low_pred, val_true = predict(low_expert, val_loader, device)
    val_high_pred, _ = predict(high_expert, val_loader, device)
    val_snr = snr[val_idx]

    threshold_rows = []
    for threshold in sorted(np.unique(val_snr)):
        val_routed = route_predictions(val_low_pred, val_high_pred, val_snr, int(threshold))
        threshold_rows.append(
            {
                "threshold": int(threshold),
                "val_acc": float(np.mean(val_routed == val_true)),
            }
        )
    best_row = max(threshold_rows, key=lambda row: row["val_acc"])
    selected_threshold = int(best_row["threshold"])

    print("Predicting test set with both experts...")
    test_low_pred, test_true = predict(low_expert, test_loader, device)
    test_high_pred, _ = predict(high_expert, test_loader, device)
    test_snr = snr[test_idx]
    test_pred = route_predictions(test_low_pred, test_high_pred, test_snr, selected_threshold)

    test_acc = float(np.mean(test_pred == test_true))
    scores = accuracy_by_snr(test_true, test_pred, test_snr)
    low_snr_acc = grouped_accuracy(scores, upper=-6)
    mid_snr_acc = grouped_accuracy(scores, lower=-4, upper=2)
    high_snr_acc = grouped_accuracy(scores, lower=4)
    matrix = confusion_matrix(test_true, test_pred, len(classes))

    metrics_json = EXPERIMENT_DIR / f"{args.run_name}_metrics.json"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "method": "SNR-aware hard routing",
                "low_expert": args.low_expert,
                "high_expert": args.high_expert,
                "selection": "threshold selected on validation overall accuracy",
                "selected_threshold": selected_threshold,
                "threshold_sweep": threshold_rows,
                "test_acc": test_acc,
                "low_snr_acc": low_snr_acc,
                "mid_snr_acc": mid_snr_acc,
                "high_snr_acc": high_snr_acc,
                "accuracy_by_snr": {str(k): v for k, v in scores.items()},
            },
            f,
            indent=2,
        )

    plot_accuracy_by_snr(scores, FIGURE_DIR / f"{args.run_name}_accuracy_by_snr.png")
    plot_confusion_matrix(matrix, classes, FIGURE_DIR / f"{args.run_name}_confusion_matrix.png")

    print()
    print("SNR-aware hard routing complete")
    print("=" * 50)
    print(f"Low expert:          {args.low_expert}")
    print(f"High expert:         {args.high_expert}")
    print(f"Selected threshold:  SNR <= {selected_threshold} dB -> low expert")
    print(f"Best validation acc: {best_row['val_acc']:.4f}")
    print(f"Test accuracy:       {test_acc:.4f}")
    print(f"Low-SNR accuracy:    {low_snr_acc:.4f}")
    print(f"Mid-SNR accuracy:    {mid_snr_acc:.4f}")
    print(f"High-SNR accuracy:   {high_snr_acc:.4f}")
    print(f"Metrics JSON:        {metrics_json}")


if __name__ == "__main__":
    main()
