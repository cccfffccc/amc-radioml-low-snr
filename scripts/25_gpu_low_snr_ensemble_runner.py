from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"
LOG_DIR = PROJECT_ROOT / "experiments" / "gpu_runs"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "22_train_low_snr_shrinkage_msnet.py"
ENSEMBLE_SCRIPT = PROJECT_ROOT / "scripts" / "24_guarded_snr_moe_low_ensemble.py"
HIGH_EXPERT = "iq_ap_fusion"


def parse_seed_list(seed_text: str) -> list[int]:
    seeds: list[int] = []
    for part in seed_text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Invalid seed range: {part}")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(part))
    return list(dict.fromkeys(seeds))


def parse_int_list(text: str) -> list[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a long GPU experiment for low-SNR expert ensembling."
    )
    parser.add_argument("--seeds", type=str, default="42-51", help="Seed list or ranges, e.g. 42-51 or 42,43,44.")
    parser.add_argument("--ensemble-sizes", type=str, default="1,3,5,10")
    parser.add_argument("--run-prefix", type=str, default="low_snr_shrinkage_msnet_gpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-train-per-group", type=int, default=700)
    parser.add_argument("--max-val-samples", type=int, default=0, help="0 means use all low-SNR validation samples.")
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--low-snr-upper", type=int, default=-6)
    parser.add_argument("--high-expert", type=str, default=HIGH_EXPERT)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--force", action="store_true", help="Retrain even if a checkpoint already exists.")
    parser.add_argument("--augment", action="store_true", help="Enable mild time-shift and amplitude augmentation.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate available checkpoints.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_command(command: list[str], log_path: Path, dry_run: bool) -> int:
    print()
    print("Command:")
    print(" ".join(command))
    print(f"Log: {log_path}")
    if dry_run:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return process.wait()


def run_name_for_seed(prefix: str, seed: int) -> str:
    return f"{prefix}_s{seed}"


def checkpoint_exists(run_name: str) -> bool:
    return (MODEL_DIR / f"{run_name}.pt").exists()


def metrics_exists(run_name: str) -> bool:
    return (EXPERIMENT_DIR / f"{run_name}_metrics.json").exists()


def train_seed(args: argparse.Namespace, seed: int, timestamp: str) -> str:
    run_name = run_name_for_seed(args.run_prefix, seed)
    if checkpoint_exists(run_name) and metrics_exists(run_name) and not args.force:
        print(f"Skip existing checkpoint: {run_name}")
        return run_name

    command = [
        args.python,
        str(TRAIN_SCRIPT),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--low-snr-upper",
        str(args.low_snr_upper),
        "--max-train-per-group",
        str(args.max_train_per_group),
        "--max-val-samples",
        str(args.max_val_samples),
        "--seed",
        str(seed),
        "--run-name",
        run_name,
    ]
    if args.augment:
        command.append("--augment")

    log_path = LOG_DIR / timestamp / f"train_{run_name}.log"
    code = run_command(command, log_path, args.dry_run)
    if code != 0:
        raise RuntimeError(f"Training failed for {run_name}; exit code {code}")
    return run_name


def evaluate_ensemble(
    args: argparse.Namespace,
    low_experts: list[str],
    ensemble_size: int,
    timestamp: str,
) -> str:
    selected = low_experts[:ensemble_size]
    if len(selected) < ensemble_size:
        raise ValueError(f"Need {ensemble_size} experts, only have {len(selected)}")

    run_name = f"guarded_snr_moe_{args.run_prefix}_ens{ensemble_size}"
    command = [
        args.python,
        str(ENSEMBLE_SCRIPT),
        "--low-experts",
        ",".join(selected),
        "--high-expert",
        args.high_expert,
        "--batch-size",
        str(args.batch_size),
        "--run-name",
        run_name,
    ]
    log_path = LOG_DIR / timestamp / f"eval_{run_name}.log"
    code = run_command(command, log_path, args.dry_run)
    if code != 0:
        raise RuntimeError(f"Ensemble evaluation failed for {run_name}; exit code {code}")
    return run_name


def read_metrics(run_name: str) -> dict:
    path = EXPERIMENT_DIR / f"{run_name}_metrics.json"
    if not path.exists():
        return {"run_name": run_name, "missing_metrics": True}
    return json.loads(path.read_text(encoding="utf-8"))


def write_summary(
    args: argparse.Namespace,
    timestamp: str,
    low_experts: list[str],
    ensemble_runs: list[str],
) -> Path:
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "args": vars(args),
        "low_experts": [read_metrics(run_name) for run_name in low_experts],
        "ensemble_runs": [read_metrics(run_name) for run_name in ensemble_runs],
    }
    summary_path = LOG_DIR / timestamp / "summary.json"
    if not args.dry_run:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary_path


def main() -> None:
    args = parse_args()
    seeds = parse_seed_list(args.seeds)
    ensemble_sizes = parse_int_list(args.ensemble_sizes)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("GPU low-SNR ensemble runner")
    print("=" * 50)
    print(f"Project: {PROJECT_ROOT}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        print("Warning: CUDA is not available. The run will use CPU and may be slow.")
    print(f"Seeds: {seeds}")
    print(f"Ensemble sizes: {ensemble_sizes}")
    print(f"Run prefix: {args.run_prefix}")
    print(f"High expert: {args.high_expert}")

    if not (MODEL_DIR / f"{args.high_expert}.pt").exists():
        raise FileNotFoundError(
            f"Missing high expert checkpoint: {MODEL_DIR / f'{args.high_expert}.pt'}"
        )

    start = time.time()
    low_experts: list[str] = []
    if args.eval_only:
        low_experts = [run_name_for_seed(args.run_prefix, seed) for seed in seeds]
    else:
        for seed in seeds:
            low_experts.append(train_seed(args, seed, timestamp))

    available_low_experts = low_experts if args.dry_run else [name for name in low_experts if checkpoint_exists(name)]
    if not available_low_experts:
        raise RuntimeError("No low-SNR expert checkpoints are available for evaluation.")

    ensemble_runs: list[str] = []
    for size in ensemble_sizes:
        if size <= len(available_low_experts):
            ensemble_runs.append(evaluate_ensemble(args, available_low_experts, size, timestamp))
        else:
            print(f"Skip ensemble size {size}: only {len(available_low_experts)} experts available.")

    summary_path = write_summary(args, timestamp, available_low_experts, ensemble_runs)
    elapsed_hours = (time.time() - start) / 3600

    print()
    print("GPU low-SNR ensemble runner complete")
    print("=" * 50)
    print(f"Elapsed hours: {elapsed_hours:.2f}")
    print(f"Summary: {summary_path}")
    print("Final ensemble runs:")
    for run_name in ensemble_runs:
        metrics = read_metrics(run_name)
        print(
            f"  {run_name}: "
            f"overall={metrics.get('test_acc', float('nan')):.4f} "
            f"low={metrics.get('low_snr_acc', float('nan')):.4f} "
            f"mid={metrics.get('mid_snr_acc', float('nan')):.4f} "
            f"high={metrics.get('high_snr_acc', float('nan')):.4f}"
        )


if __name__ == "__main__":
    main()
