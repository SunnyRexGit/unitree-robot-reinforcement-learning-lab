"""Sample one body-frame velocity command for each episode."""

import numpy as np


COMMAND_KEYS = ("forward_velocity", "lateral_velocity", "yaw_rate")


def validate_ranges(config: dict) -> np.ndarray:
    ranges = np.asarray([config[name] for name in COMMAND_KEYS], dtype=np.float64)
    if ranges.shape != (3, 2) or not np.isfinite(ranges).all() or np.any(ranges[:, 0] > ranges[:, 1]):
        raise ValueError("Command ranges must be three finite [lower, upper] pairs")
    return ranges


def sample_command(rng: np.random.Generator, ranges: np.ndarray, stationary_fraction: float) -> np.ndarray:
    if rng.random() < stationary_fraction:
        return np.zeros(3)
    return rng.uniform(ranges[:, 0], ranges[:, 1])
