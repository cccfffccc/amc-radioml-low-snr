from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = PROJECT_ROOT / "scripts" / "22_train_low_snr_shrinkage_msnet.py"
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a"
DATA_PATH = DATA_DIR / "radioml2016_10a_dataset.npz"
SPLIT_PATH = DATA_DIR / "splits_seed42.npz"
MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def load_base_module():
    spec = importlib.util.spec_from_file_location("low_snr_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load base script: {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_base_module()


class SNRDegradationDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        snr: np.ndarray,
        examples: list[tuple[int, int | None]],
        seed: int,
    ):
        self.x = x
        self.y = y
        self.snr = snr
        self.examples = examples
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index, target_snr = self.examples[item]
        x_item = self.x[index].astype(np.float32).copy()
        if target_snr is not None:
            x_item = self.degrade_to_snr(x_item, int(self.snr[index]), target_snr)
        y_item = torch.tensor(int(self.y[index]), dtype=torch.long)
        return torch.from_numpy(x_item.astype(np.float32)), y_item

    def degrade_to_snr(self, x_item: np.ndarray, source_snr: int, target_snr: int) -> np.ndarray:
        if target_snr >= source_snr:
            return x_item
        signal_power = float(np.mean(x_item**2))
        source_linear = 10.0 ** (source_snr / 10.0)
        target_linear = 10.0 ** (target_snr / 10.0)
        added_noise_power = max(signal_power / target_linear - signal_power / source_linear, 0.0)
        noise = self.rng.normal(0.0, np.sqrt(added_noise_power), size=x_item.shape).astype(np.float32)
        return x_item + noise


def parse_int_list(text: str) -> list[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a low-SNR expert with SNR-degradation augmentation.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--low-snr-upper", type=int, default=-6)
    parser.add_argument("--target-snrs", type=str, default="-12,-10,-8,-6")
    parser.add_argument("--max-real-per-group", type=int, default=700)
    parser.add_argument("--max-aug-per-group", type=int, default=500)
    parser.add_argument("--source-snr-min", type=int, default=-2)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="low_snr_degrade_msnet")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_training_examples(
    train_idx: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    low_snr_upper: int,
    target_snrs: list[int],
    max_real_per_group: int,
    max_aug_per_group: int,
    source_snr_min: int,
    seed: int,
) -> list[tuple[int, int | None]]:
    rng = np.random.default_rng(seed)
    examples: list[tuple[int, int | None]] = []
    classes = sorted(np.unique(y[train_idx]))

    low_idx = train_idx[snr[train_idx] <= low_snr_upper]
    for class_index in classes:
        for snr_value in sorted(np.unique(snr[low_idx])):
            group = low_idx[(y[low_idx] == class_index) & (snr[low_idx] == snr_value)]
            if len(group) == 0:
                continue
            n = min(max_real_per_group, len(group))
            examples.extend((int(index), None) for index in rng.choice(group, size=n, replace=False))

    source_idx = train_idx[snr[train_idx] >= source_snr_min]
    for class_index in classes:
        class_sources = source_idx[y[source_idx] == class_index]
        for target_snr in target_snrs:
            valid_sources = class_sources[snr[class_sources] > target_snr]
            if len(valid_sources) == 0:
                continue
            n = min(max_aug_per_group, len(valid_sources))
            examples.extend((int(index), int(target_snr)) for index in rng.choice(valid_sources, size=n, replace=False))

    rng.shuffle(examples)
    return examples


def select_low_snr_validation(indices: np.ndarray, snr: np.ndarray, upper: int, max_samples: int, seed: int) -> np.ndarray:
    low_indices = indices[snr[indices] <= upper]
    if max_samples <= 0 or len(low_indices) <= max_samples:
        return low_indices
    rng = np.random.default_rng(seed)
    return rng.choice(low_indices, size=max_samples, replace=False)


def plot_history(history: list[dict[str, float]], output: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, [row["train_acc"] for row in history], marker="o", label="train")
    ax.plot(epochs, [row["val_acc"] for row in history], marker="o", label="val low-SNR")
    ax.set_title("Low-SNR SNR-Degradation MSNet Training History")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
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
    target_snrs = parse_int_list(args.target_snrs)

    train_examples = build_training_examples(
        train_idx=train_idx,
        y=y,
        snr=snr,
        low_snr_upper=args.low_snr_upper,
        target_snrs=target_snrs,
        max_real_per_group=args.max_real_per_group,
        max_aug_per_group=args.max_aug_per_group,
        source_snr_min=args.source_snr_min,
        seed=args.seed,
    )
    val_subset = select_low_snr_validation(
        val_idx, snr, upper=args.low_snr_upper, max_samples=args.max_val_samples, seed=args.seed
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Train examples: {len(train_examples)}")
    print(f"Validation low-SNR subset size: {len(val_subset)}")
    print(f"Test size: {len(test_idx)}")
    print(f"Target SNRs for degradation: {target_snrs}")

    train_loader = DataLoader(
        SNRDegradationDataset(x, y, snr, train_examples, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        base.RadioMLDataset(x, y, val_subset), batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        base.RadioMLDataset(x, y, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = base.LowSNRShrinkageMSNet(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_val_acc = -1.0
    checkpoint_path = MODEL_DIR / f"{args.run_name}.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = base.run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = base.run_epoch(model, val_loader, criterion, device)
        scheduler.step()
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
    test_pred, test_true = base.predict(model, test_loader, device)
    test_snr = snr[test_idx]
    test_acc = float(np.mean(test_pred == test_true))
    scores = base.accuracy_by_snr(test_true, test_pred, test_snr)
    low_snr_acc = base.grouped_accuracy(scores, upper=args.low_snr_upper)
    mid_snr_acc = base.grouped_accuracy(scores, lower=-4, upper=2)
    high_snr_acc = base.grouped_accuracy(scores, lower=4)
    matrix = base.confusion_matrix(test_true, test_pred, len(classes))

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
                "method": "low-SNR residual shrinkage expert with SNR-degradation augmentation",
                "device": str(device),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "low_snr_upper": args.low_snr_upper,
                "target_snrs": target_snrs,
                "source_snr_min": args.source_snr_min,
                "max_real_per_group": args.max_real_per_group,
                "max_aug_per_group": args.max_aug_per_group,
                "train_example_count": int(len(train_examples)),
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
    base.plot_accuracy_by_snr(scores, FIGURE_DIR / f"{args.run_name}_accuracy_by_snr.png")
    base.plot_confusion_matrix(matrix, classes, FIGURE_DIR / f"{args.run_name}_confusion_matrix.png")

    print()
    print("Low-SNR SNR-degradation expert complete")
    print("=" * 55)
    print(f"Best low-SNR val accuracy: {best_val_acc:.4f}")
    print(f"Full test accuracy:        {test_acc:.4f}")
    print(f"Low-SNR accuracy:          {low_snr_acc:.4f}")
    print(f"Mid-SNR accuracy:          {mid_snr_acc:.4f}")
    print(f"High-SNR accuracy:         {high_snr_acc:.4f}")
    print(f"Checkpoint:                {checkpoint_path}")
    print(f"Metrics JSON:              {metrics_json}")


if __name__ == "__main__":
    main()
