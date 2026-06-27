from pathlib import Path

import numpy as np

from amc.synthetic_iq import MODULATION_NAMES, SyntheticConfig, generate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_iq_dataset.npz"


def main() -> None:
    config = SyntheticConfig()
    x, y, snr = generate_dataset(config)

    np.savez_compressed(
        OUTPUT_PATH,
        x=x,
        y=y,
        snr=snr,
        classes=np.array(MODULATION_NAMES),
        samples_per_example=config.samples_per_example,
        random_seed=config.random_seed,
    )

    print(f"Saved dataset to: {OUTPUT_PATH}")
    print(f"x shape: {x.shape}")
    print(f"y shape: {y.shape}")
    print(f"snr shape: {snr.shape}")
    print(f"classes: {', '.join(MODULATION_NAMES)}")


if __name__ == "__main__":
    main()

