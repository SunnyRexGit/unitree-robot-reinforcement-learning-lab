"""Normalized joint-position offsets; motor torque is computed by PD later."""

import numpy as np


def position_targets(action, nominal, scale, lower, upper):
    action = np.asarray(action, dtype=np.float64)
    if action.shape != nominal.shape or not np.isfinite(action).all():
        raise ValueError(f"Action must have shape {nominal.shape} and finite values")
    applied = np.clip(action, -1.0, 1.0)
    target = np.clip(nominal + scale * applied, lower, upper)
    return applied, target, bool(np.any(action != applied))
