"""Coordinate conventions: MuJoCo quaternions are w, x, y, z."""

import numpy as np


def yaw_quaternion(yaw: float) -> np.ndarray:
    if not np.isfinite(yaw):
        raise ValueError("Yaw must be finite")
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
