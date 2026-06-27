from __future__ import annotations

import argparse
import csv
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


class RadioMLIQAPDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, indices: np.ndarray):
        self.x = x
        self.y = y
        self.indices = indices.astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = self.indices[item]
        iq = self.x[index].astype(np.float32)
        i_channel = iq[0]
        q_channel = iq[1]
        amplitude = np.sqrt(i_channel**2 + q_channel**2).astype(np.float32)
        phase_cos = (i_channel / (amplitude + 1e-8)).astype(np.float32)
        phase_sin = (q_channel / (amplitude + 1e-8)).astype(np.float32)
        ap = np.stack([amplitude, phase_cos, phase_sin], axis=0).astype(np.float32)
        label = torch.tensor(int(self.y[index]), dtype=torch.long)
        return torch.from_numpy(iq), torch.from_numpy(ap), label


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.1):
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


class FeatureBranch(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            ResidualBlock1D(128, kernel_size=3, dropout=0.1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IQAPFusionNet(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.iq_branch = FeatureBranch(in_channels=2)
        self.ap_branch = FeatureBranch(in_channels=3)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, iq: torch.Tensor, ap: torch.Tensor) -> torch.Tensor:
        iq_feature = self.iq_branch(iq)
        ap_feature = self.ap_branch(ap)
        return self.classifier(torch.cat([iq_feature, ap_feature], dim=1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an I/Q + amplitude-phase fusion model on RadioML 2016.10A.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train-per-group", type=int, default=300)
    parser.add_argument("--max-val-samples", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="iq_ap_fusion")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_balanced_train_subset(
    train_idx: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    max_per_group: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for class_index in sorted(np.unique(y[train_idx])):
        for snr_value in sorted(np.unique(snr[train_idx])):
            group = train_idx[(y[train_idx] == class_index) & (snr[train_idx] == snr_value)]
            n = min(max_per_group, len(group))
            selected.append(rng.choice(group, size=n, replace=False))
    return rng.permutation(np.concatenate(selected))


def select_random_subset(indices: np.ndarray, max_samples: int, seed: int) -> np.ndarray:
    if max_samples <= 0 or len(indices) <= max_samples:
        return indices
    rng = np.random.default_rng(seed)
    return rng.choice(indices, size=max_samples, replace=False)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total = 0
    for batch_iq, batch_ap, batch_y in loader:
        batch_iq = batch_iq.to(device)
        batch_ap = batch_ap.to(device)
        batch_y = batch_y.to(device)
        if is_train:
            optimizer.zero_grad()
        logits = model(batch_iq, batch_ap)
        loss = criterion(logits, batch_y)
        if is_train:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * len(batch_y)
        total_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
        total += len(batch_y)
    return total_loss / total, total_correct / total


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    labels = []
    for batch_iq, batch_ap, batch_y in loader:
        logits = model(batch_iq.to(device), batch_ap.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(batch_y.numpy())
    return np.concatenate(predictions), np.concatenate(labels)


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


def plot_history(history: list[dict[str, float]], output: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, [row["train_acc"] for row in history], marker="o", label="train")
    ax.plot(epochs, [row["val_acc"] for row in history], marker="o", label="val")
    ax.set_title("I/Q + A/P Fusion Training History")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)


def plot_accuracy_by_snr(scores: dict[int, float], output: Path) -> None:
    snr_values = sorted(scores)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(snr_values, [scores[snr] for snr in snr_values], marker="o", linewidth=1.8)
    ax.set_title("I/Q + A/P Fusion: Test Accuracy by SNR")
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
    ax.set_title("I/Q + A/P Fusion: Normalized Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH, allow_pickle=True)
    splits = np.load(SPLIT_PATH)
    x = data["x"]
    y = data["y"]
    snr = data["snr"]
    classes = data["classes"]
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    train_subset = select_balanced_train_subset(
        train_idx, y, snr, max_per_group=args.max_train_per_group, seed=args.seed
    )
    val_subset = select_random_subset(val_idx, args.max_val_samples, seed=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Train subset size: {len(train_subset)}")
    print(f"Validation subset size: {len(val_subset)}")
    print(f"Test size: {len(test_idx)}")

    train_loader = DataLoader(
        RadioMLIQAPDataset(x, y, train_subset), batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        RadioMLIQAPDataset(x, y, val_subset), batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        RadioMLIQAPDataset(x, y, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = IQAPFusionNet(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    best_val_acc = -1.0
    checkpoint_path = MODEL_DIR / f"{args.run_name}.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes.tolist(),
                    "args": vars(args),
                    "best_val_acc": best_val_acc,
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_pred, test_true = predict(model, test_loader, device)
    test_snr = snr[test_idx]
    test_acc = float(np.mean(test_pred == test_true))
    scores = accuracy_by_snr(test_true, test_pred, test_snr)
    low_snr_acc = grouped_accuracy(scores, upper=-6)
    mid_snr_acc = grouped_accuracy(scores, lower=-4, upper=2)
    high_snr_acc = grouped_accuracy(scores, lower=4)
    matrix = confusion_matrix(test_true, test_pred, len(classes))

    history_csv = EXPERIMENT_DIR / f"{args.run_name}_history.csv"
    with history_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        )
        writer.writeheader()
        writer.writerows(history)

    metrics_json = EXPERIMENT_DIR / f"{args.run_name}_metrics.json"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "method": "I/Q + amplitude-phase fusion",
                "device": str(device),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "max_train_per_group": args.max_train_per_group,
                "train_subset_size": int(len(train_subset)),
                "validation_subset_size": int(len(val_subset)),
                "test_size": int(len(test_idx)),
                "best_val_acc": float(best_val_acc),
                "test_acc": test_acc,
                "low_snr_acc": low_snr_acc,
                "mid_snr_acc": mid_snr_acc,
                "high_snr_acc": high_snr_acc,
                "accuracy_by_snr": {str(k): v for k, v in scores.items()},
            },
            f,
            indent=2,
        )

    plot_history(history, FIGURE_DIR / f"{args.run_name}_training_history.png")
    plot_accuracy_by_snr(scores, FIGURE_DIR / f"{args.run_name}_accuracy_by_snr.png")
    plot_confusion_matrix(matrix, classes, FIGURE_DIR / f"{args.run_name}_confusion_matrix.png")

    print()
    print("I/Q + A/P fusion complete")
    print("=" * 50)
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print(f"Test accuracy:     {test_acc:.4f}")
    print(f"Low-SNR accuracy:  {low_snr_acc:.4f}")
    print(f"Mid-SNR accuracy:  {mid_snr_acc:.4f}")
    print(f"High-SNR accuracy: {high_snr_acc:.4f}")
    print(f"Checkpoint:        {checkpoint_path}")
    print(f"Metrics JSON:      {metrics_json}")


if __name__ == "__main__":
    main()
