"""Fixed-clock flat trot. Contact vectors use FR, FL, RR, RL order."""
import math

from gymnasium import spaces
import mujoco
import numpy as np

from go2_rl.envs.go2_env import Go2Env
from go2_rl.mdp.rewards import REWARD_NAMES
from go2_rl.utils.config import load_config


class TrotEnv(Go2Env):
    def __init__(self, *, trot_config=None, **kwargs):
        super().__init__(**kwargs)
        self.trot = trot_config if trot_config is not None else load_config("configs/training.yaml")["trot"]
        self.reward_settings["linear_tracking_variance"] = self.trot["linear_tracking_variance"]
        self.reward_settings["weights"] = {k: self.trot["weights"][k] for k in REWARD_NAMES}
        self.feet = [self.model.geom(name).id for name in ("FR", "FL", "RR", "RL")]
        self.foot_index = {g: i for i, g in enumerate(self.feet)}
        self.observation_space = spaces.Box(-self.observation_clip, self.observation_clip,
                                            shape=(47,), dtype=np.float32)

    @property
    def phase(self):
        return math.tau * ((self.elapsed_steps * self.control_dt * self.trot["frequency"]) % 1)

    def _observation(self, state):
        return np.append(super()._observation(state),
                         np.array([math.sin(self.phase), math.cos(self.phase)], dtype=np.float32))

    def reset(self, *, seed=None, options=None):
        return super().reset(seed=seed, options={**(options or {}), "command": self.trot["command"]})

    def _contacts(self):
        support = np.zeros(4, dtype=bool)
        slip = 0.
        force, twist = np.zeros(6), np.zeros(6)
        for j, contact in enumerate(self.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            g = b if self.model.geom_bodyid[a] == 0 else a if self.model.geom_bodyid[b] == 0 else -1
            if g not in self.foot_index:
                continue
            mujoco.mj_contactForce(self.model, self.data, j, force)
            if force[0] <= self.termination_settings["contact_force_threshold_n"]:
                continue
            support[self.foot_index[g]] = True
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, g, twist, 0)
            v = twist[3:] + np.cross(twist[:3], contact.pos - self.data.geom_xpos[g])
            slip += float(v[:2] @ v[:2])
        return support, slip

    def step(self, action):
        obs, _, done, timeout, info = super().step(action)
        support, slip = self._contacts()
        s = math.sin(self.phase)
        desired = np.array([False, True, True, False]) if s >= 0 else np.array([True, False, False, True])
        match = float(np.mean(support == desired))
        # Soften the contact target within about one action of a phase switch.
        blend = min(1., abs(s) / 0.25)
        heights = self.data.geom_xpos[self.feet, 2] - self.model.geom_size[self.feet, 0]
        heights -= [self.ground_height(*self.data.geom_xpos[g, :2]) for g in self.feet]
        error = (heights[~desired] - self.trot["clearance_m"] * abs(s)) / self.trot["clearance_sigma_m"]
        extra = {
            "trot": (blend * match + (1-blend) * 0.5) * info["raw_reward_terms"]["linear_velocity_tracking"],
            "clearance": float(np.mean(np.exp(-error**2))),
            "slip": slip,
        }
        info.update(contacts=support, desired=desired, match=match)
        info["raw_reward_terms"].update(extra)
        info["reward_terms"].update({k: v * self.trot["weights"][k] * self.control_dt for k,v in extra.items()})
        reward = sum(info["reward_terms"].values())
        if not math.isfinite(reward):
            raise FloatingPointError("Nonfinite trot reward")
        return obs, reward, done, timeout, info
