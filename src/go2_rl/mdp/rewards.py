"""Velocity tracking and course-specific reward terms."""

import numpy as np

from go2_rl.robots.sensors import BaseState


def slope_reward(weights, *, elevation, best, dx, y, yaw, supported,
                 failed, outside, success, timeout, dt):
    """Pay each metre of supported terrain ascent only once per episode."""
    peak = max(best, elevation) if supported and not failed else best
    raw = {
        "height_gain": peak - best,
        "forward_progress": min(dx, 0.) if failed else dx,
        "lateral_error": y**2,
        "heading_error": 1. - float(np.cos(yaw)),
        "summit": float(success),
        "outside_lane": float(outside),
        "timeout": float(timeout),
    }
    weighted = {
        k: float(value * weights[k] * (dt if k in ("lateral_error", "heading_error") else 1.))
        for k, value in raw.items()
    }
    if not np.isfinite(list(weighted.values())).all():
        raise FloatingPointError("Nonfinite slope reward")
    return peak, weighted, raw


REWARD_NAMES = (
    "linear_velocity_tracking", "yaw_rate_tracking", "upright", "body_height",
    "torque_penalty", "action_rate_penalty", "angular_velocity_penalty",
    "vertical_velocity_penalty", "joint_velocity_penalty", "termination_penalty",
)


def calculate_reward(
    state: BaseState, command, velocities, torque_cost: float, action_change,
    terminated: bool, settings: dict, control_dt: float, *, tracking_xy=None,
) -> tuple[float, dict, dict]:
    if tracking_xy is None:
        tracking_xy = state.linear_velocity[:2]
    raw = {
        "linear_velocity_tracking": float(np.exp(-np.sum((tracking_xy - command[:2]) ** 2)
                                                   / settings["linear_tracking_variance"])),
        "yaw_rate_tracking": float(np.exp(-(state.angular_velocity[2] - command[2]) ** 2
                                            / settings["yaw_tracking_variance"])),
        "upright": float(np.clip(-state.projected_gravity[2], 0.0, 1.0)),
        "body_height": float(np.exp(-(state.position[2] - settings["target_height_m"]) ** 2
                                      / settings["height_tracking_variance"])),
        "torque_penalty": float(torque_cost),
        "action_rate_penalty": float(np.mean(action_change ** 2)),
        "angular_velocity_penalty": float(np.mean(state.angular_velocity[:2] ** 2)),
        "vertical_velocity_penalty": float(state.linear_velocity[2] ** 2),
        "joint_velocity_penalty": float(np.mean(velocities ** 2)),
        "termination_penalty": float(terminated),
    }
    # Running rewards are rates integrated over the policy timestep. The
    # terminal cost is charged once, without a timestep multiplier.
    weighted = {
        name: float(raw[name] * settings["weights"][name]
                    * (1.0 if name == "termination_penalty" else control_dt))
        for name in REWARD_NAMES
    }
    total = float(sum(weighted.values()))
    if not np.isfinite(total):
        raise FloatingPointError("Reward became nonfinite")
    return total, weighted, raw
