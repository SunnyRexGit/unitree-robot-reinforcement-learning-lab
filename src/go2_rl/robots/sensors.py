"""Body-frame state reading; linear velocity is used only for task rewards."""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class BaseState:
    position: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    projected_gravity: np.ndarray

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(-self.projected_gravity[2], -1, 1))))


def read_base_state(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> BaseState:
    velocity = np.empty(6)
    # For mjOBJ_BODY the local orientation is its inertial frame (ximat),
    # which need not match the robot frame. Read world-oriented velocity and
    # explicitly rotate with xmat into the base_link axes instead.
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    rotation = data.xmat[body_id].reshape(3, 3)
    return BaseState(
        data.xpos[body_id].copy(), rotation.T @ velocity[3:], rotation.T @ velocity[:3],
        rotation.T @ np.array([0.0, 0.0, -1.0]),
    )
