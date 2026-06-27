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


class AugmentedRadioMLDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        snr: np.ndarray,
        indices: np.ndarray,
        augment: bool = False,
        seed: int = 42,
    ):
        self.x = x
        self.y = y
        self.snr = snr
        self.indices = indices.astype(np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def _augment_iq(self, sample: np.ndarray) -> np.ndarray:
        augmented = sample.copy()

        if self.rng.random() < 0.7:
            theta = self.rng.uniform(-np.pi, np.pi)
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            i = augmented[0].copy()
            q = augmented[1].copy()
            augmented[0] = i * cos_t - q * sin_t
            augmented[1] = i * sin_t + q * cos_t

        if self.rng.random() < 0.5:
            scale = self.rng.uniform(0.85, 1.15)
            augmented *= scale

        if self.rng.random() < 0.5:
            shift = int(self.rng.integers(-8, 9))
            augmented = np.roll(augmented, shift=shift, axis=1)

        if self.rng.random() < 0.3:
            rms = np.sqrt(np.mean(augmented**2)) + 1e-8
            noise_std = 0.03 * rms
            noise = self.rng.normal(0.0, noise_std, size=augmented.shape).astype(np.float32)
            augmented = augmented + noise

        return augmented.astype(np.float32)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = self.indices[item]
        x_item = self.x[index].astype(np.float32, copy=False)
        if self.augment:
            x_item = self._augment_iq(x_item)
        y_item = torch.tensor(int(self.y[index]), dtype=torch.long)
        snr_item = torch.tensor(int(self.snr[index]), dtype=torch.long)
        return torch.from_numpy(x_item).float(), y_item, snr_item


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a low-SNR robust CNN baseline.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train-per-group", type=int, default=200)
    parser.add_argument("--max-val-samples", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="cnn_low_snr_aug_quick")
    parser.add_argument("--low-snr-threshold", type=int, default=-6)
    parser.add_argument("--mid-snr-threshold", type=int, default=2)
    parser.add_argument("--low-snr-weight", type=float, default=2.0)
    parser.add_argument("--mid-snr-weight", type=float, default=1.3)
    parser.add_argument("--disable-augmentation", action="store_true")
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


def snr_weights(
    snr_batch: torch.Tensor,
    low_threshold: int,
    mid_threshold: int,
    low_weight: float,
    mid_weight: float,
    device: torch.device,
) -> torch.Tensor:
    weights = torch.ones_like(snr_batch, dtype=torch.float32, device=device)
    weights = torch.where(snr_batch <= low_threshold, torch.tensor(low_weight, device=device), weights)
    weights = torch.where(
        (snr_batch > low_threshold) & (snr_batch <= mid_threshold),
        torch.tensor(mid_weight, device=device),
        weights,
    )
    return weights


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total = 0

    for batch_x, batch_y, batch_snr in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        batch_snr = batch_snr.to(device)

        if is_train:
            optimizer.zero_grad()

        logits = model(batch_x)
        sample_losses = criterion(logits, batch_y)
        if is_train:
            weights = snr_weights(
                batch_snr,
                args.low_snr_threshold,
                args.mid_snr_threshold,
                args.low_snr_weight,
                args.mid_snr_weight,
                device,
            )
            loss = (sample_losses * weights).mean()
        else:
            loss = sample_losses.mean()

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
    for batch_x, batch_y, _batch_snr in loader:
        logits = model(batch_x.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(batch_y.numpy())
    return np.concatenate(predictions), np.concatenate(labels)


def accuracy_by_snr(y_true: np.ndarray, y_pred: np.ndarray, snr_values: np.ndarray) -> dict[int, float]:
    scores = {}
    for snr_value in sorted(np.unique(snr_values)):
        mask = snr_values == snr_value
        scores[int(snr_value)] = float(np.mean(y_pred[mask] == y_true[mask]))
    return scores


def grouped_accuracy(scores: dict[int, float], upper_bound: int | None = None, lower_bound: int | None = None) -> float:
    selected = []
    for snr_value, score in scores.items():
        if upper_bound is not None and snr_value > upper_bound:
            continue
        if lower_bound is not None and snr_value < lower_bound:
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
    ax.set_title("Low-SNR Augmented CNN Training History")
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
    ax.plot(snr_values, [scores[value] for value in snr_values], marker="o", linewidth=1.8)
    ax.set_title("Low-SNR Augmented CNN: Test Accuracy by SNR")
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
    ax.set_title("Low-SNR Augmented CNN: Normalized Confusion Matrix")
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
        AugmentedRadioMLDataset(x, y, snr, train_subset, augment=not args.disable_augmentation, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        AugmentedRadioMLDataset(x, y, snr, val_subset, augment=False, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        AugmentedRadioMLDataset(x, y, snr, test_idx, augment=False, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = CNNBaseline(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    best_val_acc = -1.0
    checkpoint_path = MODEL_DIR / f"{args.run_name}.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, args, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, args)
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
    snr_scores = accuracy_by_snr(test_true, test_pred, test_snr)
    low_snr_acc = grouped_accuracy(snr_scores, upper_bound=args.low_snr_threshold)
    mid_snr_acc = grouped_accuracy(snr_scores, lower_bound=args.low_snr_threshold + 2, upper_bound=args.mid_snr_threshold)
    high_snr_acc = grouped_accuracy(snr_scores, lower_bound=args.mid_snr_threshold + 2)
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
                "low_snr_threshold": args.low_snr_threshold,
                "mid_snr_threshold": args.mid_snr_threshold,
                "low_snr_weight": args.low_snr_weight,
                "mid_snr_weight": args.mid_snr_weight,
                "augmentation_enabled": not args.disable_augmentation,
                "augmentations": []
                if args.disable_augmentation
                else ["phase_rotation", "amplitude_scaling", "time_shift", "light_noise"],
                "accuracy_by_snr": {str(k): v for k, v in snr_scores.items()},
            },
            f,
            indent=2,
        )

    plot_history(history, FIGURE_DIR / f"{args.run_name}_training_history.png")
    plot_accuracy_by_snr(snr_scores, FIGURE_DIR / f"{args.run_name}_accuracy_by_snr.png")
    plot_confusion_matrix(matrix, classes, FIGURE_DIR / f"{args.run_name}_confusion_matrix.png")

    print()
    print("Low-SNR augmented CNN complete")
    print("=" * 40)
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print(f"Test accuracy:     {test_acc:.4f}")
    print(f"Low-SNR accuracy:  {low_snr_acc:.4f}")
    print(f"Mid-SNR accuracy:  {mid_snr_acc:.4f}")
    print(f"High-SNR accuracy: {high_snr_acc:.4f}")
    print(f"Checkpoint:        {checkpoint_path}")
    print(f"History CSV:       {history_csv}")
    print(f"Metrics JSON:      {metrics_json}")


if __name__ == "__main__":
    main()
