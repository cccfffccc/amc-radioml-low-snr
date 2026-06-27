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


class ChannelShrinkage(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.threshold = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        abs_x = torch.abs(x)
        scale = self.threshold(abs_x).unsqueeze(-1)
        threshold = torch.mean(abs_x, dim=2, keepdim=True) * scale
        return torch.sign(x) * torch.relu(abs_x - threshold)


class ResidualShrinkageBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
        )
        self.shrinkage = ChannelShrinkage(channels)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv(x)
        residual = self.shrinkage(residual)
        return self.activation(x + residual)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x).unsqueeze(-1)


class MultiScaleSEBlock(nn.Module):
    def __init__(self, in_channels: int, branch_channels: int = 32):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(branch_channels),
                    nn.ReLU(),
                )
                for kernel_size in (3, 5, 9, 15)
            ]
        )
        out_channels = branch_channels * len(self.branches)
        self.se = SEBlock(out_channels)
        self.proj = nn.Sequential(
            nn.Conv1d(out_channels, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.proj(self.se(x))


class LowSNRShrinkageMSNet(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            ResidualShrinkageBlock(64, kernel_size=7, dropout=0.1),
            nn.MaxPool1d(kernel_size=2),
        )
        self.multi_scale = MultiScaleSEBlock(64, branch_channels=32)
        self.backbone = nn.Sequential(
            ResidualShrinkageBlock(128, kernel_size=5, dropout=0.15),
            nn.MaxPool1d(kernel_size=2),
            ResidualShrinkageBlock(128, kernel_size=3, dropout=0.15),
            ResidualShrinkageBlock(128, kernel_size=3, dropout=0.15),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p=0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.multi_scale(x)
        x = self.backbone(x)
        return self.head(x)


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
        return self.classifier(torch.cat([self.iq_branch(iq), self.ap_branch(ap)], dim=1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate guarded SNR-MoE with a low-SNR expert and high-SNR expert.")
    parser.add_argument("--low-expert", type=str, default="low_snr_shrinkage_msnet")
    parser.add_argument("--high-expert", type=str, default="iq_ap_fusion")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--guard-tolerance", type=float, default=0.01)
    parser.add_argument("--run-name", type=str, default="guarded_snr_moe_shrinkage_iqap")
    return parser.parse_args()


def load_model(model: nn.Module, run_name: str, device: torch.device) -> nn.Module:
    checkpoint = torch.load(MODEL_DIR / f"{run_name}.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_low(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    labels = []
    for batch_x, batch_y in loader:
        logits = model(batch_x.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(batch_y.numpy())
    return np.concatenate(predictions), np.concatenate(labels)


@torch.no_grad()
def predict_high(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    labels = []
    for batch_iq, batch_ap, batch_y in loader:
        logits = model(batch_iq.to(device), batch_ap.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(batch_y.numpy())
    return np.concatenate(predictions), np.concatenate(labels)


def route_predictions(low_pred: np.ndarray, high_pred: np.ndarray, snr_values: np.ndarray, threshold: int) -> np.ndarray:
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


def summarize_predictions(y_true: np.ndarray, y_pred: np.ndarray, snr_values: np.ndarray) -> dict[str, float | dict[int, float]]:
    scores = accuracy_by_snr(y_true, y_pred, snr_values)
    return {
        "overall": float(np.mean(y_pred == y_true)),
        "very_low_snr_le_minus12": grouped_accuracy(scores, upper=-12),
        "low_snr_le_minus6": grouped_accuracy(scores, upper=-6),
        "mid_snr_minus4_to_2": grouped_accuracy(scores, lower=-4, upper=2),
        "high_snr_ge_4": grouped_accuracy(scores, lower=4),
        "accuracy_by_snr": scores,
    }


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def plot_accuracy_by_snr(scores: dict[int, float], output: Path) -> None:
    snr_values = sorted(scores)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(snr_values, [scores[snr] for snr in snr_values], marker="o", linewidth=1.8)
    ax.set_title("Guarded SNR-MoE: Test Accuracy by SNR")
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
    ax.set_title("Guarded SNR-MoE: Normalized Confusion Matrix")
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

    val_low_loader = DataLoader(RadioMLDataset(x, y, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_low_loader = DataLoader(RadioMLDataset(x, y, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_high_loader = DataLoader(RadioMLIQAPDataset(x, y, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_high_loader = DataLoader(RadioMLIQAPDataset(x, y, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)

    low_model = load_model(LowSNRShrinkageMSNet(num_classes=len(classes)), args.low_expert, device)
    high_model = load_model(IQAPFusionNet(num_classes=len(classes)), args.high_expert, device)

    print("Predicting validation set...")
    val_low_pred, val_true = predict_low(low_model, val_low_loader, device)
    val_high_pred, _ = predict_high(high_model, val_high_loader, device)
    val_snr = snr[val_idx]

    high_val_summary = summarize_predictions(val_true, val_high_pred, val_snr)
    min_mid = float(high_val_summary["mid_snr_minus4_to_2"]) - args.guard_tolerance
    min_high = float(high_val_summary["high_snr_ge_4"]) - args.guard_tolerance

    threshold_rows = []
    feasible_rows = []
    for threshold in sorted(np.unique(val_snr)):
        routed = route_predictions(val_low_pred, val_high_pred, val_snr, int(threshold))
        summary = summarize_predictions(val_true, routed, val_snr)
        row = {
            "threshold": int(threshold),
            "overall": float(summary["overall"]),
            "very_low_snr_le_minus12": float(summary["very_low_snr_le_minus12"]),
            "low_snr_le_minus6": float(summary["low_snr_le_minus6"]),
            "mid_snr_minus4_to_2": float(summary["mid_snr_minus4_to_2"]),
            "high_snr_ge_4": float(summary["high_snr_ge_4"]),
            "feasible": bool(
                float(summary["mid_snr_minus4_to_2"]) >= min_mid
                and float(summary["high_snr_ge_4"]) >= min_high
            ),
        }
        threshold_rows.append(row)
        if row["feasible"]:
            feasible_rows.append(row)

    if not feasible_rows:
        feasible_rows = threshold_rows
    best_row = max(
        feasible_rows,
        key=lambda row: (row["low_snr_le_minus6"], row["overall"], -abs(row["threshold"] + 6)),
    )
    selected_threshold = int(best_row["threshold"])

    print("Predicting test set...")
    test_low_pred, test_true = predict_low(low_model, test_low_loader, device)
    test_high_pred, _ = predict_high(high_model, test_high_loader, device)
    test_snr = snr[test_idx]
    test_pred = route_predictions(test_low_pred, test_high_pred, test_snr, selected_threshold)
    test_summary = summarize_predictions(test_true, test_pred, test_snr)
    matrix = confusion_matrix(test_true, test_pred, len(classes))

    metrics_json = EXPERIMENT_DIR / f"{args.run_name}_metrics.json"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "method": "guarded SNR-MoE",
                "low_expert": args.low_expert,
                "high_expert": args.high_expert,
                "guard_tolerance": args.guard_tolerance,
                "selection": "maximize validation low-SNR accuracy under mid/high-SNR guardrails",
                "selected_threshold": selected_threshold,
                "high_expert_validation_summary": {
                    key: value for key, value in high_val_summary.items() if key != "accuracy_by_snr"
                },
                "threshold_sweep": threshold_rows,
                "test_acc": float(test_summary["overall"]),
                "very_low_snr_acc": float(test_summary["very_low_snr_le_minus12"]),
                "low_snr_acc": float(test_summary["low_snr_le_minus6"]),
                "mid_snr_acc": float(test_summary["mid_snr_minus4_to_2"]),
                "high_snr_acc": float(test_summary["high_snr_ge_4"]),
                "accuracy_by_snr": {str(k): v for k, v in test_summary["accuracy_by_snr"].items()},
            },
            f,
            indent=2,
        )

    plot_accuracy_by_snr(test_summary["accuracy_by_snr"], FIGURE_DIR / f"{args.run_name}_accuracy_by_snr.png")
    plot_confusion_matrix(matrix, classes, FIGURE_DIR / f"{args.run_name}_confusion_matrix.png")

    print()
    print("Guarded SNR-MoE complete")
    print("=" * 50)
    print(f"Low expert:          {args.low_expert}")
    print(f"High expert:         {args.high_expert}")
    print(f"Selected threshold:  SNR <= {selected_threshold} dB -> low expert")
    print(f"Val low-SNR acc:     {best_row['low_snr_le_minus6']:.4f}")
    print(f"Test accuracy:       {float(test_summary['overall']):.4f}")
    print(f"Very-low accuracy:   {float(test_summary['very_low_snr_le_minus12']):.4f}")
    print(f"Low-SNR accuracy:    {float(test_summary['low_snr_le_minus6']):.4f}")
    print(f"Mid-SNR accuracy:    {float(test_summary['mid_snr_minus4_to_2']):.4f}")
    print(f"High-SNR accuracy:   {float(test_summary['high_snr_ge_4']):.4f}")
    print(f"Metrics JSON:        {metrics_json}")


if __name__ == "__main__":
    main()
