"""The fixed 45-value policy observation layout for the first flat task."""

import numpy as np

from go2_rl.robots.sensors import BaseState


OBSERVATION_LAYOUT = {
    "angular_velocity": [0, 3],
    "projected_gravity": [3, 6],
    "joint_position_offsets": [6, 18],
    "joint_velocities": [18, 30],
    "velocity_commands": [30, 33],
    "previous_action": [33, 45],
}


def build_observation(
    state: BaseState, positions, velocities, nominal, command, previous_action,
    scales: dict, clip: float,
) -> np.ndarray:
    observation = np.concatenate((
        state.angular_velocity * scales["angular_velocity"],
        state.projected_gravity,
        (positions - nominal) * scales["joint_position_offsets"],
        velocities * scales["joint_velocities"],
        command * np.asarray(scales["velocity_commands"]),
        previous_action,
    ))
    if observation.shape != (45,) or not np.isfinite(observation).all():
        raise FloatingPointError("Policy observation is not a finite 45-value vector")
    return np.clip(observation, -clip, clip).astype(np.float32)
