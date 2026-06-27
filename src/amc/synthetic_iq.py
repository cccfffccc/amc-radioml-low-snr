from __future__ import annotations

from dataclasses import dataclass

import numpy as np


MODULATION_NAMES = ("BPSK", "QPSK", "16QAM")


@dataclass(frozen=True)
class SyntheticConfig:
    samples_per_example: int = 128
    examples_per_class_per_snr: int = 300
    snr_values_db: tuple[int, ...] = (-4, 0, 4, 8, 12, 16)
    random_seed: int = 42


def generate_symbols(modulation: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate ideal complex baseband symbols for one modulation type."""
    if modulation == "BPSK":
        bits = rng.integers(0, 2, size=n)
        symbols = 2 * bits - 1
        return symbols.astype(np.complex64)

    if modulation == "QPSK":
        indices = rng.integers(0, 4, size=n)
        constellation = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex64)
        return constellation[indices] / np.sqrt(2)

    if modulation == "16QAM":
        levels = np.array([-3, -1, 1, 3], dtype=np.float32)
        i = rng.choice(levels, size=n)
        q = rng.choice(levels, size=n)
        return (i + 1j * q).astype(np.complex64) / np.sqrt(10)

    raise ValueError(f"Unknown modulation: {modulation}")


def add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex AWGN according to the requested SNR."""
    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise_std = np.sqrt(noise_power / 2)
    noise = noise_std * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape))
    return (signal + noise).astype(np.complex64)


def iq_to_channels(signal: np.ndarray) -> np.ndarray:
    """Convert complex samples to shape (2, n): channel 0 is I, channel 1 is Q."""
    return np.stack([signal.real, signal.imag], axis=0).astype(np.float32)


def generate_dataset(config: SyntheticConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic AMC dataset.

    Returns:
        x: shape (num_examples, 2, samples_per_example)
        y: class indices
        snr: SNR value for each example
    """
    rng = np.random.default_rng(config.random_seed)
    x_list: list[np.ndarray] = []
    y_list: list[int] = []
    snr_list: list[int] = []

    for class_index, modulation in enumerate(MODULATION_NAMES):
        for snr_db in config.snr_values_db:
            for _ in range(config.examples_per_class_per_snr):
                clean = generate_symbols(modulation, config.samples_per_example, rng)
                noisy = add_awgn(clean, snr_db, rng)
                x_list.append(iq_to_channels(noisy))
                y_list.append(class_index)
                snr_list.append(snr_db)

    x = np.stack(x_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    snr = np.array(snr_list, dtype=np.int64)

    order = rng.permutation(len(y))
    return x[order], y[order], snr[order]


def extract_simple_features(x: np.ndarray) -> np.ndarray:
    """Extract simple, interpretable features from I/Q samples.

    The features are intentionally basic. They create a baseline, not a final
    model. A deep model should later improve on this.
    """
    complex_x = x[:, 0, :] + 1j * x[:, 1, :]
    amplitude = np.abs(complex_x)
    phase = np.angle(complex_x)

    features = np.column_stack(
        [
            amplitude.mean(axis=1),
            amplitude.std(axis=1),
            amplitude.max(axis=1),
            np.mean(np.real(complex_x), axis=1),
            np.std(np.real(complex_x), axis=1),
            np.mean(np.imag(complex_x), axis=1),
            np.std(np.imag(complex_x), axis=1),
            np.mean(np.cos(phase), axis=1),
            np.mean(np.sin(phase), axis=1),
        ]
    )
    return features.astype(np.float32)

