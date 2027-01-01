"""Resume the 53-input stair policy on fixed proportions of three terrains."""
from functools import partial
import json
import shutil

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from go2_rl.envs.trot import TrotEnv
from go2_rl.envs.course import CourseEnv
from go2_rl.envs.stairs import StairEnv
from go2_rl.training.runner import Checks, learn_exact
from go2_rl.utils.config import project_path


class Rehearsal(gym.Wrapper):
    """Use original rewards and append only missing path and support inputs."""
    def __init__(self, terrain):
        super().__init__(TrotEnv() if terrain == "flat" else CourseEnv("slope"))
        self.terrain = terrain
        limit = self.env.observation_clip
        self.observation_space = gym.spaces.Box(-limit, limit, (53,), dtype=np.float32)

    def augment(self, obs, info):
        env = self.env
        if self.terrain == "flat":
            rot = env.data.xmat[env.base_id]
            obs = np.append(obs, np.array([info["base_position"][1], np.arctan2(rot[3], rot[0])],
                                          dtype=np.float32))
        info["terrain"] = self.terrain
        return np.concatenate((obs, info["contacts"].astype(np.float32)))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["contacts"], _ = self.env._contacts()
        return self.augment(obs, info), info

    def step(self, action):
        obs, reward, done, timeout, info = self.env.step(action)
        return self.augment(obs, info), reward, done, timeout, info


def make_env(terrain):
    if terrain == "stairs":
        env = StairEnv(3)
        assert env.course.rise == .10 and env.course.count == 24
        return env
    if terrain not in ("flat", "slope"):
        raise ValueError(terrain)
    return Rehearsal(terrain)


def retention(model, norm, folder):
    """Compare identical nominal starts without updating the training statistics."""
    results = {}
    for terrain in ("flat", "slope"):
        with make_env(terrain) as env:
            obs, _ = env.reset(seed=123, options={"randomize": False})
            velocities = []
            while True:
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                obs, _, done, timeout, info = env.step(action)
                velocities.append(info.get("world_velocity",info["base_linear_velocity"])[0])
                if done or timeout:
                    break
            results[terrain] = dict(seconds=len(velocities)*env.unwrapped.control_dt,
                                    vx=float(np.mean(velocities)), final_x=float(info["base_position"][0]),
                                    final_y=float(info["base_position"][1]), reasons=info["termination_reasons"],
                                    success=bool(info.get("is_success", timeout and not done)))
    (folder/"retention.json").write_text(json.dumps(results,indent=2))
    print(f"平地完整存活 / 斜坡登顶 {results}", flush=True)


class MixedChecks(Checks):
    def save_check(self):
        super().save_check()
        n = self.model.num_timesteps
        if n == self.total or n % self.retention_interval == 0:
            retention(self.model, self.training_env, self.root/f"{n:07d}")


def train_mixed(cfg, smoke=False):
    root = project_path("runs") / (cfg["task"] + ("_smoke" if smoke else ""))
    checkpoint = project_path(cfg["initial_checkpoint"])
    root.mkdir(exist_ok=False)
    shutil.copytree(project_path("configs"), root/"configs")
    shutil.copy2(checkpoint/"metrics.json", root/"baseline.json")
    factories = [partial(make_env, kind) for kind,count in cfg["workers"].items() for _ in range(count)]
    total = 4096 if smoke else cfg["total_timesteps"]
    interval = 4096 if smoke else cfg["checkpoint_interval"]
    assert all(n % len(factories) == 0 for n in (total, interval, cfg["rollout_size"]))
    torch.set_num_threads(1)
    print(f"Go2 mixed | {total} 步 | {cfg['workers']} | 每 {interval} 步评估", flush=True)
    workers = SubprocVecEnv(factories, start_method="spawn")
    try:
        norm = VecNormalize.load(checkpoint/"vecnormalize.pkl", workers)
        norm.training = norm.norm_reward = True
        model = PPO.load(checkpoint/"policy.zip", env=norm, device="cpu",
                         n_steps=cfg["rollout_size"]//len(factories),
                         tensorboard_log=str(root/"tensorboard"))
        assert model.observation_space.shape == (53,) and model.policy.optimizer.state
        print(f"已加载 {checkpoint}，53 维 PPO、优化器及归一化统计已恢复，新增步数独立计数",flush=True)
        retention(model, norm, root)
        with StairEnv(3, render_mode="rgb_array") as env:
            shutil.copy2(env.course.path, root)
            checks = MixedChecks(root, total, interval, env)
            checks.retention_interval = cfg["retention_interval"]
            learn_exact(model, checks, total, len(factories))
    finally:
        workers.close()
