from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = PROJECT_ROOT / "scripts" / "23_guarded_snr_moe.py"
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "radioml2016_10a"
DATA_PATH = DATA_DIR / "radioml2016_10a_dataset.npz"
SPLIT_PATH = DATA_DIR / "splits_seed42.npz"
MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def load_base_module():
    spec = importlib.util.spec_from_file_location("guarded_snr_moe_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load base script: {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_base_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Guarded SNR-MoE with an ensemble of low-SNR experts.")
    parser.add_argument(
        "--low-experts",
        type=str,
        default="low_snr_shrinkage_msnet,low_snr_shrinkage_msnet_seed43,low_snr_shrinkage_msnet_seed44",
        help="Comma-separated low-SNR expert run names.",
    )
    parser.add_argument("--high-expert", type=str, default="iq_ap_fusion")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--guard-tolerance", type=float, default=0.01)
    parser.add_argument("--run-name", type=str, default="guarded_snr_moe_low_ensemble")
    return parser.parse_args()


def load_low_experts(run_names: list[str], num_classes: int, device: torch.device) -> list[nn.Module]:
    models = []
    for run_name in run_names:
        checkpoint_path = MODEL_DIR / f"{run_name}.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing low expert checkpoint: {checkpoint_path}")
        model = base.LowSNRShrinkageMSNet(num_classes=num_classes)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        models.append(model)
    return models


def load_high_expert(run_name: str, num_classes: int, device: torch.device) -> nn.Module:
    checkpoint_path = MODEL_DIR / f"{run_name}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing high expert checkpoint: {checkpoint_path}")
    model = base.IQAPFusionNet(num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_low_ensemble(models: list[nn.Module], loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    labels = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        logits_sum = None
        for model in models:
            logits = model(batch_x)
            logits_sum = logits if logits_sum is None else logits_sum + logits
        mean_logits = logits_sum / len(models)
        predictions.append(mean_logits.argmax(dim=1).cpu().numpy())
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


def plot_accuracy_by_snr(scores: dict[int, float], output: Path) -> None:
    snr_values = sorted(scores)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(snr_values, [scores[snr] for snr in snr_values], marker="o", linewidth=1.8)
    ax.set_title("Guarded SNR-MoE Low-Ensemble: Test Accuracy by SNR")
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
    ax.set_title("Guarded SNR-MoE Low-Ensemble: Normalized Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=180)


def main() -> None:
    args = parse_args()
    low_expert_names = [name.strip() for name in args.low_experts.split(",") if name.strip()]
    if not low_expert_names:
        raise ValueError("At least one low expert is required.")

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
    print(f"Low experts: {', '.join(low_expert_names)}")
    print(f"High expert: {args.high_expert}")

    val_low_loader = DataLoader(base.RadioMLDataset(x, y, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_low_loader = DataLoader(base.RadioMLDataset(x, y, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_high_loader = DataLoader(base.RadioMLIQAPDataset(x, y, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_high_loader = DataLoader(base.RadioMLIQAPDataset(x, y, test_idx), batch_size=args.batch_size, shuffle=False, num_workers=0)

    low_models = load_low_experts(low_expert_names, len(classes), device)
    high_model = load_high_expert(args.high_expert, len(classes), device)

    print("Predicting validation set...")
    val_low_pred, val_true = predict_low_ensemble(low_models, val_low_loader, device)
    val_high_pred, _ = predict_high(high_model, val_high_loader, device)
    val_snr = snr[val_idx]

    high_val_summary = base.summarize_predictions(val_true, val_high_pred, val_snr)
    min_mid = float(high_val_summary["mid_snr_minus4_to_2"]) - args.guard_tolerance
    min_high = float(high_val_summary["high_snr_ge_4"]) - args.guard_tolerance

    threshold_rows = []
    feasible_rows = []
    for threshold in sorted(np.unique(val_snr)):
        routed = base.route_predictions(val_low_pred, val_high_pred, val_snr, int(threshold))
        summary = base.summarize_predictions(val_true, routed, val_snr)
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
    test_low_pred, test_true = predict_low_ensemble(low_models, test_low_loader, device)
    test_high_pred, _ = predict_high(high_model, test_high_loader, device)
    test_snr = snr[test_idx]
    test_pred = base.route_predictions(test_low_pred, test_high_pred, test_snr, selected_threshold)
    test_summary = base.summarize_predictions(test_true, test_pred, test_snr)
    matrix = base.confusion_matrix(test_true, test_pred, len(classes))

    metrics_json = EXPERIMENT_DIR / f"{args.run_name}_metrics.json"
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "method": "guarded SNR-MoE with low-SNR expert ensemble",
                "low_experts": low_expert_names,
                "high_expert": args.high_expert,
                "guard_tolerance": args.guard_tolerance,
                "selection": "maximize validation low-SNR accuracy under mid/high-SNR guardrails",
                "selected_threshold": selected_threshold,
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
    print("Guarded SNR-MoE low-ensemble complete")
    print("=" * 58)
    print(f"Low experts:         {', '.join(low_expert_names)}")
    print(f"High expert:         {args.high_expert}")
    print(f"Selected threshold:  SNR <= {selected_threshold} dB -> low ensemble")
    print(f"Val low-SNR acc:     {best_row['low_snr_le_minus6']:.4f}")
    print(f"Test accuracy:       {float(test_summary['overall']):.4f}")
    print(f"Very-low accuracy:   {float(test_summary['very_low_snr_le_minus12']):.4f}")
    print(f"Low-SNR accuracy:    {float(test_summary['low_snr_le_minus6']):.4f}")
    print(f"Mid-SNR accuracy:    {float(test_summary['mid_snr_minus4_to_2']):.4f}")
    print(f"High-SNR accuracy:   {float(test_summary['high_snr_ge_4']):.4f}")
    print(f"Metrics JSON:        {metrics_json}")


if __name__ == "__main__":
    main()
