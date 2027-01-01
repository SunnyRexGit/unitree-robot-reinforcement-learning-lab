"""A first, explicitly flat-terrain Gymnasium environment for Unitree Go2."""

import os
import sys

if sys.platform.startswith("linux") and os.environ.get("DISPLAY"):
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from go2_rl.mdp.actions import position_targets
from go2_rl.mdp.commands import sample_command, validate_ranges
from go2_rl.mdp.observations import OBSERVATION_LAYOUT, build_observation
from go2_rl.mdp.rewards import REWARD_NAMES, calculate_reward
from go2_rl.mdp.terminations import failure_reasons, forbidden_contact
from go2_rl.robots.joint_mapping import JointMapping, joint_vector
from go2_rl.robots.pd_controller import PDController
from go2_rl.robots.sensors import read_base_state
from go2_rl.utils.config import finite_float, load_config, positive_integer, project_path
from go2_rl.utils.transforms import yaw_quaternion
from go2_rl.utils.viewer import passive_viewer


class Go2Env(gym.Env):
    """12 position-offset actions, 45 proprioceptive observations, 50 Hz steps.

    Base linear velocity is privileged information used for rewards and info,
    not part of the policy observation. Each reset samples one velocity command
    which remains constant until the episode ends.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self, config_path="configs/environment.yaml", render_mode=None,
        max_episode_steps=None, width=None, height=None,
    ):
        super().__init__()
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        if mujoco.__version__ != "3.3.6":
            raise ValueError("Use the project's MuJoCo 3.3.6 environment")
        self.render_mode = render_mode
        self.config = load_config(config_path)
        self.robot_config = load_config(self.config["robot_config"])
        self.task_config = load_config(self.config["task_config"])
        if self.task_config["task_name"] != "flat_locomotion":
            raise ValueError("This first environment implements only flat_locomotion")
        if project_path(self.task_config["scene"]) != project_path(self.config["scene"]):
            raise ValueError("Task and environment must refer to the same scene")
        self._load_scene()
        self.physics_dt = finite_float(self.config["physics"]["timestep_seconds"], "timestep", minimum=1e-6)
        self.frame_skip = positive_integer(self.config["physics"]["substeps_per_action"], "substeps_per_action")
        self.control_dt = self.physics_dt * self.frame_skip
        self.model.opt.timestep = self.physics_dt
        self.metadata = {**type(self).metadata, "render_fps": max(1, int(round(1 / self.control_dt)))}
        episode = self.config["episode"]
        duration = finite_float(episode["max_duration_seconds"], "episode duration", minimum=self.control_dt)
        count = int(round(duration / self.control_dt))
        if not np.isclose(count * self.control_dt, duration, atol=1e-9, rtol=0):
            raise ValueError("Episode duration must be a multiple of control_dt")
        self.max_episode_steps = count if max_episode_steps is None else positive_integer(max_episode_steps, "max_episode_steps")
        self.initial_height = finite_float(episode["initial_base_height_m"], "initial height", minimum=0.2)
        self.reset_noise = {
            key: finite_float(episode["reset_noise"][key], f"reset_noise.{key}", minimum=0)
            for key in ("position_xy_m", "yaw_rad", "joint_position_rad", "joint_velocity_rad_s")
        }
        self.mapping = JointMapping.from_names(
            self.model, self.robot_config["joint_order"], self.robot_config["actuator_order"],
        )
        if self.mapping.count != 12 or self.model.nu != 12:
            raise ValueError("Expected the complete 12-motor Go2 model")
        control = self.robot_config["control"]
        if control["action_mode"] != "joint_position_offset" or control["simulator_input"] != "torque":
            raise ValueError("Expected normalized position offsets with torque motor inputs")
        self.nominal = joint_vector(control["nominal_joint_positions"], 12, "nominal pose")
        self.action_scale = joint_vector(control["action_scale"], 12, "action scale")
        if np.any(self.action_scale <= 0):
            raise ValueError("Action scales must be positive")
        if np.any(self.nominal < self.mapping.position_lower) or np.any(self.nominal > self.mapping.position_upper):
            raise ValueError("Nominal pose exceeds joint limits")
        self.controller = PDController(self.mapping, control["kp"], control["kd"])
        self.base_id = self._id(mujoco.mjtObj.mjOBJ_BODY, self.robot_config["base_body"])
        root_joint = int(self.model.body_jntadr[self.base_id])
        if root_joint < 0 or self.model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Go2 base must have a free joint")
        self.base_qpos_address = int(self.model.jnt_qposadr[root_joint])
        self.keyframe_id = self._id(mujoco.mjtObj.mjOBJ_KEY, self.robot_config["reference_keyframe"])
        self.foot_ids = {self._id(mujoco.mjtObj.mjOBJ_GEOM, name) for name in self.task_config["foot_geom_names"]}
        if len(self.foot_ids) != 4:
            raise ValueError("Expected four distinct foot geometries")
        self.command_ranges = validate_ranges(self.task_config["command_ranges"])
        self.stationary_fraction = finite_float(self.task_config["stationary_fraction"], "stationary_fraction", minimum=0)
        if self.stationary_fraction > 1:
            raise ValueError("stationary_fraction must be at most 1")
        self.reward_settings = self.task_config["rewards"]
        for key in ("linear_tracking_variance", "yaw_tracking_variance", "height_tracking_variance", "target_height_m"):
            self.reward_settings[key] = finite_float(self.reward_settings[key], key, minimum=1e-9)
        if set(self.reward_settings["weights"]) != set(REWARD_NAMES):
            raise ValueError("Reward weights must match the implemented reward terms")
        self.reward_settings["weights"] = {
            key: finite_float(value, f"reward.{key}") for key, value in self.reward_settings["weights"].items()
        }
        self.termination_settings = self.task_config["termination"]
        for key in ("min_base_height_m", "max_base_height_m", "max_tilt_deg", "joint_limit_tolerance_rad", "contact_force_threshold_n"):
            self.termination_settings[key] = finite_float(self.termination_settings[key], key, minimum=0)
        if (self.termination_settings["min_base_height_m"] >= self.termination_settings["max_base_height_m"]
                or not 0 < self.termination_settings["max_tilt_deg"] < 180):
            raise ValueError("Invalid height or tilt failure thresholds")
        if not isinstance(self.termination_settings["forbidden_contact"], bool):
            raise ValueError("forbidden_contact must be a boolean")
        if not self.termination_settings["min_base_height_m"] <= self.initial_height <= self.termination_settings["max_base_height_m"]:
            raise ValueError("Initial height must lie within the configured healthy height range")
        observation = self.config["observations"]
        if not all(observation[key] is True for key in OBSERVATION_LAYOUT):
            raise ValueError("This version uses all six observation groups in the fixed 45-value layout")
        self.scales = observation["scales"].copy()
        for key in ("angular_velocity", "joint_position_offsets", "joint_velocities"):
            self.scales[key] = finite_float(self.scales[key], key, minimum=1e-9)
        self.scales["velocity_commands"] = joint_vector(self.scales["velocity_commands"], 3, "command scales")
        if np.any(self.scales["velocity_commands"] <= 0):
            raise ValueError("Command observation scales must be positive")
        self.observation_clip = finite_float(observation["clip"], "observation clip", minimum=1)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(12,), dtype=np.float32)
        self.observation_space = spaces.Box(-self.observation_clip, self.observation_clip, shape=(45,), dtype=np.float32)
        self.width = positive_integer(self.config["render"]["width"] if width is None else width, "render width")
        self.height = positive_integer(self.config["render"]["height"] if height is None else height, "render height")
        self.data = mujoco.MjData(self.model)
        self.command = np.zeros(3)
        self.previous_action = np.zeros(12)
        self.elapsed_steps = 0
        self._needs_reset = True
        self._closed = False
        self._viewer = None
        self._viewer_context = None
        self._renderer = None

    def _load_scene(self):
        self.model = mujoco.MjModel.from_xml_path(str(project_path(self.config["scene"])))
        world_geoms = np.flatnonzero(self.model.geom_bodyid == 0)
        if (len(world_geoms) != 1 or self.model.geom_type[world_geoms[0]] != mujoco.mjtGeom.mjGEOM_PLANE
                or not np.allclose(self.model.geom_pos[world_geoms[0]], 0)
                or not np.allclose(self.model.geom_quat[world_geoms[0]], [1, 0, 0, 0])):
            raise ValueError("This version requires a level plane at z=0; terrain-aware reset is not implemented")

    def ground_height(self, x, y):
        return 0.0

    def _id(self, kind, name):
        index = mujoco.mj_name2id(self.model, kind, name)
        if index < 0:
            raise ValueError(f"MJCF name not found: {name}")
        return index

    def _assert_finite(self):
        if not all(np.isfinite(array).all() for array in (self.data.qpos, self.data.qvel, self.data.qacc, self.data.ctrl)):
            raise FloatingPointError("MuJoCo produced a nonfinite state or motor control")

    def _observation(self, state):
        return build_observation(
            state, self.mapping.read_positions(self.data), self.mapping.read_velocities(self.data),
            self.nominal, self.command, self.previous_action, self.scales, self.observation_clip,
        )

    def _info(self, state):
        return {
            "command": self.command.astype(np.float32).copy(),
            "base_position": state.position.copy(),
            "base_linear_velocity": state.linear_velocity.copy(),
            "tilt_deg": state.tilt_deg,
            "simulation_time": float(self.data.time),
            "elapsed_steps": self.elapsed_steps,
        }

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("Environment is closed")
        super().reset(seed=seed)
        options = {} if options is None else dict(options)
        if set(options) - {"randomize", "spawn_xy", "yaw", "command"}:
            raise ValueError("Unknown reset option; use randomize, spawn_xy, yaw, command")
        randomize = options.get("randomize", True)
        if not isinstance(randomize, bool):
            raise ValueError("randomize must be a boolean")
        rng = self.np_random
        amplitude = self.reset_noise["position_xy_m"] if randomize else 0
        xy = np.asarray(options.get("spawn_xy", rng.uniform(-amplitude, amplitude, 2)), dtype=np.float64)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("spawn_xy must contain two finite coordinates")
        amplitude = self.reset_noise["yaw_rad"] if randomize else 0
        yaw = finite_float(options.get("yaw", rng.uniform(-amplitude, amplitude)), "reset yaw")
        if "command" in options:
            command = np.asarray(options["command"], dtype=np.float64)
            if command.shape != (3,) or not np.isfinite(command).all():
                raise ValueError("command must contain three finite velocities")
        else:
            command = sample_command(rng, self.command_ranges, self.stationary_fraction)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.keyframe_id)
        address = self.base_qpos_address
        self.data.qpos[address:address + 3] = [xy[0], xy[1], self.initial_height]
        self.data.qpos[address + 3:address + 7] = yaw_quaternion(yaw)
        amplitude = self.reset_noise["joint_position_rad"] if randomize else 0
        self.data.qpos[self.mapping.qpos_indices] = np.clip(
            self.nominal + rng.uniform(-amplitude, amplitude, 12), self.mapping.position_lower, self.mapping.position_upper,
        )
        self.data.qvel[:] = 0
        amplitude = self.reset_noise["joint_velocity_rad_s"] if randomize else 0
        self.data.qvel[self.mapping.qvel_indices] = rng.uniform(-amplitude, amplitude, 12)
        self.data.ctrl[:] = 0
        self.command = command.copy()
        self.previous_action[:] = 0
        self.elapsed_steps = 0
        self._needs_reset = False
        mujoco.mj_forward(self.model, self.data)
        self._assert_finite()
        state = read_base_state(self.model, self.data, self.base_id)
        if self.render_mode == "human":
            self.render()
        return self._observation(state), self._info(state)

    def step(self, action):
        if self._closed:
            raise RuntimeError("Environment is closed")
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping or after an episode ends")
        applied, target, action_clipped = position_targets(
            action, self.nominal, self.action_scale, self.mapping.position_lower, self.mapping.position_upper,
        )
        self._assert_finite()
        torque_cost = 0.0
        saturations = 0
        torque_scale = np.maximum(np.abs(self.mapping.torque_lower), np.abs(self.mapping.torque_upper))
        for _ in range(self.frame_skip):
            output = self.controller.apply(self.data, target)
            torque_cost += float(np.mean((output.torques / torque_scale) ** 2)) / self.frame_skip
            saturations += output.saturation_count
            before = float(self.data.time)
            mujoco.mj_step(self.model, self.data)
            if not np.isclose(self.data.time - before, self.physics_dt, rtol=0, atol=1e-10):
                raise FloatingPointError("MuJoCo time jumped or reset during step")
            mujoco.mj_forward(self.model, self.data)
            self._assert_finite()
            if np.any(self.data.warning.number):
                raise FloatingPointError("MuJoCo issued a simulation warning")
        self.elapsed_steps += 1
        state = read_base_state(self.model, self.data, self.base_id)
        positions = self.mapping.read_positions(self.data)
        body_contact = forbidden_contact(
            self.model, self.data, self.foot_ids, self.termination_settings["contact_force_threshold_n"],
        )
        # Rewards and safety limits use terrain-relative height. Info stays in world coordinates.
        world_z = state.position[2]
        state.position[2] -= self.ground_height(*state.position[:2])
        reasons = failure_reasons(
            state, positions, self.mapping.position_lower, self.mapping.position_upper,
            body_contact, self.termination_settings,
        )
        terminated = bool(reasons)
        truncated = bool(self.elapsed_steps >= self.max_episode_steps and not terminated)
        reward, weighted, raw = calculate_reward(
            state, self.command, self.mapping.read_velocities(self.data), torque_cost,
            applied - self.previous_action, terminated, self.reward_settings, self.control_dt,
            tracking_xy=(self.data.xmat[self.base_id].reshape(3, 3) @ state.linear_velocity)[:2]
            if self.reward_settings.get("world_xy_tracking") else None,
        )
        state.position[2] = world_z
        self.previous_action = applied.copy()
        self._needs_reset = terminated or truncated
        info = self._info(state)
        info.update({
            "reward_terms": weighted, "raw_reward_terms": raw,
            "termination_reasons": reasons, "action_clipped": action_clipped,
            "torque_saturation_fraction": saturations / (self.frame_skip * self.mapping.count),
        })
        if self.render_mode == "human":
            self.render()
        return self._observation(state), reward, terminated, truncated, info

    @property
    def viewer_closed(self):
        return self._viewer is not None and not self._viewer.is_running()

    def render(self):
        if self._closed:
            raise RuntimeError("Environment is closed")
        if self.render_mode is None:
            return None
        if self._needs_reset and self.elapsed_steps == 0:
            raise gym.error.ResetNeeded("Call reset() before render()")
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer_context = passive_viewer(self.model, self.data)
                self._viewer = self._viewer_context.__enter__()
                with self._viewer.lock():
                    self._viewer.cam.distance = 1.5
                    self._viewer.cam.elevation = -20
                    self._viewer.cam.azimuth = 135
            if self._viewer.is_running():
                with self._viewer.lock():
                    self._viewer.cam.lookat[:] = self.data.xpos[self.base_id]
                self._viewer.sync()
            return None
        if self._renderer is None:
            self.model.vis.global_.offwidth = max(self.width, self.model.vis.global_.offwidth)
            self.model.vis.global_.offheight = max(self.height, self.model.vis.global_.offheight)
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = self.data.xpos[self.base_id]
        camera.distance, camera.elevation, camera.azimuth = 1.5, -20, 135
        if getattr(self, "route_camera", False):
            camera.azimuth, camera.elevation = 74, -16
            camera.lookat[0] += .08
        self._renderer.update_scene(self.data, camera=camera)
        if getattr(self, "route_camera", False):
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        return self._renderer.render().copy()

    def close(self):
        if self._closed:
            return
        try:
            if self._viewer_context is not None:
                self._viewer_context.__exit__(None, None, None)
            if self._renderer is not None:
                self._renderer.close()
        finally:
            self._viewer = self._viewer_context = self._renderer = None
            self._closed = True
