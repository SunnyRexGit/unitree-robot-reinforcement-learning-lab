"""Joint-space PD control with MJCF position and torque limits."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .joint_mapping import JointMapping, joint_vector


@dataclass(frozen=True)
class PDOutput:
    target_positions: np.ndarray
    raw_torques: np.ndarray
    torques: np.ndarray

    @property
    def saturation_count(self) -> int:
        return int(np.count_nonzero(self.raw_torques != self.torques))


class PDController:
    """tau = feedforward + kp * (q_target - q) + kd * (dq_target - dq)."""

    def __init__(self, mapping: JointMapping, kp, kd):
        self.mapping = mapping
        self.kp = joint_vector(kp, mapping.count, "kp")
        self.kd = joint_vector(kd, mapping.count, "kd")
        if np.any(self.kp < 0) or np.any(self.kd < 0):
            raise ValueError("PD gains cannot be negative")

    def compute(
        self, positions, velocities, target_positions,
        target_velocities=0.0, feedforward=0.0,
    ) -> PDOutput:
        count = self.mapping.count
        q = joint_vector(positions, count, "positions")
        dq = joint_vector(velocities, count, "velocities")
        target = joint_vector(target_positions, count, "target_positions")
        target = np.clip(target, self.mapping.position_lower, self.mapping.position_upper)
        dq_target = joint_vector(target_velocities, count, "target_velocities")
        ff = joint_vector(feedforward, count, "feedforward")
        with np.errstate(over="ignore", invalid="ignore"):
            raw = ff + self.kp * (target - q) + self.kd * (dq_target - dq)
        if not np.isfinite(raw).all():
            raise ValueError("PD computation produced nonfinite torques")
        limited = np.clip(raw, self.mapping.torque_lower, self.mapping.torque_upper)
        return PDOutput(target, raw, limited)

    def apply(self, data: mujoco.MjData, target_positions) -> PDOutput:
        result = self.compute(
            self.mapping.read_positions(data),
            self.mapping.read_velocities(data), target_positions,
        )
        data.ctrl[self.mapping.actuator_indices] = result.torques
        return result
