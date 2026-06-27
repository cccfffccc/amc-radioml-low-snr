from __future__ import annotations

import csv
import json
from pathlib import Path

from amc.radioml import DEFAULT_RAW_DIR, find_radioml_file, load_radioml_dict, summarize_radioml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = PROJECT_ROOT / "experiments" / "radioml2016_10a_summary.json"
SUMMARY_CSV = PROJECT_ROOT / "experiments" / "radioml2016_10a_key_summary.csv"


def print_missing_file_message() -> None:
    raw_dir = PROJECT_ROOT / DEFAULT_RAW_DIR
    print("RadioML 2016.10A file was not found.")
    print()
    print("Please download the dataset file and place it here:")
    print(f"  {raw_dir}")
    print()
    print("Expected filename:")
    print("  RML2016.10a_dict.pkl")
    print()
    print("Then run:")
    print("  python scripts\\07_inspect_radioml.py")


def write_key_summary_csv(summary: dict) -> None:
    rows = summary["key_summaries"]
    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["modulation", "snr_db", "shape", "dtype", "examples", "bytes"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    dataset_path = find_radioml_file(PROJECT_ROOT)
    if dataset_path is None:
        print_missing_file_message()
        return

    print(f"Loading dataset: {dataset_path}")
    data = load_radioml_dict(dataset_path)
    summary = summarize_radioml(data)

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_key_summary_csv(summary)

    print()
    print("RadioML 2016.10A summary")
    print("=" * 40)
    print(f"Number of keys: {summary['num_keys']}")
    print(f"Modulations ({summary['num_modulations']}): {', '.join(summary['modulations'])}")
    print(f"SNR values ({summary['num_snrs']}): {summary['snrs_db']}")
    print(f"Total examples: {summary['total_examples']}")
    print(f"Total array size: {summary['total_array_bytes'] / (1024 ** 2):.2f} MB")
    print()
    print(f"Saved JSON summary: {SUMMARY_JSON}")
    print(f"Saved CSV summary:  {SUMMARY_CSV}")


if __name__ == "__main__":
    main()

