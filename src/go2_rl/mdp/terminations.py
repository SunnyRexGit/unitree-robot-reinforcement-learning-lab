"""Physical failures are distinct from the episode time limit."""

import mujoco
import numpy as np


def forbidden_contact(model, data, foot_ids: set[int], force_threshold: float) -> bool:
    force = np.zeros(6)
    for index, contact in enumerate(data.contact):
        first, second = int(contact.geom1), int(contact.geom2)
        body1, body2 = model.geom_bodyid[[first, second]]
        robot_geom = second if body1 == 0 and body2 != 0 else first if body2 == 0 and body1 != 0 else None
        if robot_geom is not None and robot_geom not in foot_ids:
            mujoco.mj_contactForce(model, data, index, force)
            if force[0] > force_threshold:
                return True
    return False


def failure_reasons(state, positions, lower, upper, body_contact: bool, settings: dict) -> list[str]:
    reasons = []
    if not settings["min_base_height_m"] <= state.position[2] <= settings["max_base_height_m"]:
        reasons.append("base_height")
    if state.tilt_deg > settings["max_tilt_deg"]:
        reasons.append("tilt")
    excess = np.maximum(lower - positions, positions - upper)
    if np.any(excess > settings["joint_limit_tolerance_rad"]):
        reasons.append("joint_limit")
    if settings["forbidden_contact"] and body_contact:
        reasons.append("forbidden_contact")
    return reasons
