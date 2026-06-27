from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_RAW_DIR = Path("data") / "raw" / "radioml2016_10a"
DEFAULT_FILENAMES = (
    "RML2016.10a_dict.pkl",
    "RML2016.10A_dict.pkl",
    "RML2016.10a.pkl",
)


def find_radioml_file(project_root: Path) -> Path | None:
    raw_dir = project_root / DEFAULT_RAW_DIR
    for filename in DEFAULT_FILENAMES:
        candidate = raw_dir / filename
        if candidate.exists():
            return candidate
    return None


def load_radioml_dict(path: Path) -> dict[tuple[str, int], np.ndarray]:
    with path.open("rb") as f:
        data: Any = pickle.load(f, encoding="latin1")
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dictionary, got {type(data)!r}")
    return data


def summarize_radioml(data: dict[tuple[str, int], np.ndarray]) -> dict[str, Any]:
    mods = sorted({key[0] for key in data})
    snrs = sorted({int(key[1]) for key in data})
    key_summaries = []
    total_examples = 0
    total_bytes = 0

    for mod, snr in sorted(data.keys(), key=lambda item: (item[0], int(item[1]))):
        array = data[(mod, snr)]
        total_examples += int(array.shape[0])
        total_bytes += int(array.nbytes)
        key_summaries.append(
            {
                "modulation": mod,
                "snr_db": int(snr),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "examples": int(array.shape[0]),
                "bytes": int(array.nbytes),
            }
        )

    return {
        "num_keys": len(data),
        "modulations": mods,
        "snrs_db": snrs,
        "num_modulations": len(mods),
        "num_snrs": len(snrs),
        "total_examples": total_examples,
        "total_array_bytes": total_bytes,
        "key_summaries": key_summaries,
    }


def get_example(
    data: dict[tuple[str, int], np.ndarray], modulation: str, snr_db: int, index: int = 0
) -> np.ndarray:
    key = (modulation, snr_db)
    if key not in data:
        available = ", ".join([f"{mod}@{snr}" for mod, snr in sorted(data.keys())[:10]])
        raise KeyError(f"Key {key!r} not found. First available keys: {available}")
    examples = data[key]
    if index < 0 or index >= len(examples):
        raise IndexError(f"Index {index} out of range for {key!r}; size={len(examples)}")
    return examples[index]

