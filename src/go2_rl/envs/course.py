"""Straight-line courses. Uphill policy tracks the world +X axis at y=0."""
from gymnasium import spaces
import mujoco
import numpy as np

from go2_rl.envs.trot import TrotEnv
from go2_rl.mdp.rewards import slope_reward
from go2_rl.terrains.generator import Course
from go2_rl.utils.config import load_config


class CourseEnv(TrotEnv):
    def __init__(self, terrain="flat", **kwargs):
        self.course = Course(terrain)
        if terrain == "slope":
            cfg = load_config("configs/training_slope.yaml")
            kwargs["trot_config"] = cfg["trot"]
            self.slope_weights = cfg["slope"]
        super().__init__(**kwargs)
        if terrain == "slope":
            self.observation_space = spaces.Box(-self.observation_clip, self.observation_clip,
                                                shape=(49,), dtype=np.float32)
            self.reward_settings["world_xy_tracking"] = True
        self.required_steps = round(self.course.hold/self.control_dt)

    def _heading_error(self):
        rotation = self.data.xmat[self.base_id]
        return float(np.arctan2(rotation[3], rotation[0]))

    def _observation(self, state):
        obs = super()._observation(state)
        if self.course.kind != "slope":
            return obs
        # Signed metres and radians; neither reference follows the spawn pose.
        return np.append(obs, np.array([state.position[1], self._heading_error()], dtype=np.float32))

    def _info(self, state):
        info = super()._info(state)
        if self.course.kind == "slope":
            info.update(lateral_error_m=float(state.position[1]), heading_error_rad=self._heading_error(),
                        world_velocity=self.data.xmat[self.base_id].reshape(3, 3) @ state.linear_velocity)
        return info

    def _load_scene(self):
        if self.course.kind == "flat":
            return super()._load_scene()
        if self.course.path.read_text() != self.course.xml():
            raise ValueError("Rebuild course XML with python -m go2_rl.terrains.generator")
        self.model = mujoco.MjModel.from_xml_path(str(self.course.path))

    def ground_height(self, x, y):
        return self.course.elevation(x,y)

    def reset(self, *, seed=None, options=None):
        if options and "spawn_xy" in options:
            x,y = options["spawn_xy"]
            if not (-0.5 <= x <= self.course.start-0.45 and abs(y) < self.course.lane):
                raise ValueError("Spawn on the approach, inside the lane")
        self.held = 0
        obs, info = super().reset(seed=seed, options=options)
        if self.course.kind == "slope":
            self.last_x, y, _ = info["base_position"]
            self.best_height = self.ground_height(self.last_x, y)
            info["best_height_m"] = self.best_height
        info.update(terrain=self.course.kind, is_success=False)
        return obs, info

    def step(self, action):
        obs, reward, done, timeout, info = super().step(action)
        x,y,z = info["base_position"]
        outside = abs(y) > self.course.lane
        physical_failure = done
        if outside:
            info["termination_reasons"].append("outside_lane")
            done = True
        feet = self.data.geom_xpos[self.feet]
        reached = (not done and np.all(feet[:,0] >= self.course.crest)
                   and np.all(np.abs(feet[:,1]) <= self.course.half)
                   and np.all(feet[:,0] <= self.course.center+self.course.half)
                   and info["contacts"].any() and info["tilt_deg"] < 20)
        self.held = self.held+1 if reached else 0
        # A continuous route checks ordered milestones and standing separately.
        success = self.course.kind != "route" and self.held >= self.required_steps
        info.update(terrain=self.course.kind, is_success=success, hold_steps=self.held,
                    relative_height=z-self.ground_height(x,y))
        if self.course.kind == "slope":
            timeout = timeout and not (success or done)
            self.best_height, terms, raw = slope_reward(
                self.slope_weights, elevation=self.ground_height(x,y), best=self.best_height,
                dx=x-self.last_x, y=y, yaw=info["heading_error_rad"],
                supported=info["contacts"].any(), failed=done,
                outside=outside and not physical_failure, success=success, timeout=timeout,
                dt=self.control_dt,
            )
            self.last_x = x
            info["best_height_m"] = self.best_height
            info["reward_terms"].update(terms)
            info["raw_reward_terms"].update(raw)
            reward = sum(info["reward_terms"].values())
            done = done or success
            self._needs_reset = done or timeout
        elif success or outside:
            bonus = 5.0 if success else -2.0
            info["reward_terms"]["course"] = bonus
            info["raw_reward_terms"]["course"] = bonus
            reward += bonus
            done, timeout = True, False
            self._needs_reset = True
        return obs, reward, done, timeout, info
