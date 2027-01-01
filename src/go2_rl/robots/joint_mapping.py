"""Name-based mapping between motor order and MuJoCo state/control arrays."""

from dataclasses import dataclass
from collections.abc import Sequence

import mujoco
import numpy as np


def joint_vector(value, count: int, label: str) -> np.ndarray:
    """Accept one scalar or exactly one finite value per configured motor."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(count, array.item(), dtype=np.float64)
    if array.shape != (count,) or not np.isfinite(array).all():
        raise ValueError(f"{label} must contain {count} finite values or one scalar")
    return array.copy()


@dataclass(frozen=True)
class JointMapping:
    """All arrays follow the configured motor order, not MJCF joint order."""

    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    joint_ids: np.ndarray
    qpos_indices: np.ndarray
    qvel_indices: np.ndarray
    actuator_indices: np.ndarray
    position_lower: np.ndarray
    position_upper: np.ndarray
    torque_lower: np.ndarray
    torque_upper: np.ndarray

    @property
    def count(self) -> int:
        return len(self.joint_names)

    @classmethod
    def from_names(
        cls,
        model: mujoco.MjModel,
        joint_names: Sequence[str],
        actuator_names: Sequence[str],
    ) -> "JointMapping":
        joints, actuators = tuple(joint_names), tuple(actuator_names)
        if not joints or len(joints) != len(actuators):
            raise ValueError("Joint and actuator lists must have equal nonzero lengths")
        if len(set(joints)) != len(joints) or len(set(actuators)) != len(actuators):
            raise ValueError("Duplicate joint or actuator names are not allowed")

        def lookup(kind, names):
            ids = np.array([mujoco.mj_name2id(model, kind, name) for name in names])
            if np.any(ids < 0):
                missing = [name for name, index in zip(names, ids) if index < 0]
                raise ValueError(f"Names not found in MJCF: {missing}")
            return ids

        joint_ids = lookup(mujoco.mjtObj.mjOBJ_JOINT, joints)
        actuator_ids = lookup(mujoco.mjtObj.mjOBJ_ACTUATOR, actuators)
        for joint, actuator, name in zip(joint_ids, actuator_ids, actuators):
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError("Only scalar hinge joints are supported")
            if (model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
                    or model.actuator_trnid[actuator, 0] != joint):
                raise ValueError(f"Actuator {name} does not drive its configured joint")
            if not np.allclose(model.actuator_gear[actuator], [1, 0, 0, 0, 0, 0]):
                raise ValueError(f"Actuator {name} must have unit gear for torque control")
            if not model.jnt_limited[joint] or not model.actuator_ctrllimited[actuator]:
                raise ValueError("Standing baseline requires explicit joint and motor limits")

        positions = model.jnt_range[joint_ids].copy()
        torques = model.actuator_ctrlrange[actuator_ids].copy()
        if (not np.isfinite(positions).all() or not np.isfinite(torques).all()
                or np.any(positions[:, 0] >= positions[:, 1])
                or np.any(torques[:, 0] >= torques[:, 1])):
            raise ValueError("Invalid joint or actuator limits in MJCF")
        return cls(
            joints, actuators, joint_ids,
            model.jnt_qposadr[joint_ids].copy(),
            model.jnt_dofadr[joint_ids].copy(), actuator_ids,
            positions[:, 0], positions[:, 1], torques[:, 0], torques[:, 1],
        )

    def read_positions(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qpos_indices].copy()

    def read_velocities(self, data: mujoco.MjData) -> np.ndarray:
        return data.qvel[self.qvel_indices].copy()
