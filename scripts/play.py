"""Evaluate the shipped policies from a fixed start, without updating PPO."""
import argparse
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from go2_rl.envs.course import CourseEnv
from go2_rl.envs.route import RouteEnv
from go2_rl.envs.stairs import StairEnv
from go2_rl.envs.trot import TrotEnv
from go2_rl.utils.config import project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("flat", "slope", "stairs", "route"))
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    mode = "human" if args.gui else None
    factory = {
        "flat": lambda: TrotEnv(render_mode=mode),
        "slope": lambda: CourseEnv("slope", render_mode=mode),
        "stairs": lambda: StairEnv(3, render_mode=mode),
        "route": lambda: RouteEnv(render_mode=mode),
    }[args.task]
    folder = project_path("weights") / ("mixed" if args.task == "stairs" else args.task)
    model = PPO.load(folder / "policy.zip", device="cpu")
    vec = DummyVecEnv([factory])
    try:
        norm = VecNormalize.load(folder / "vecnormalize.pkl", vec)
        norm.training = norm.norm_reward = False
        env = vec.envs[0]
        obs, _ = env.reset(seed=123, options={"randomize": False})
        start = time.monotonic()
        speeds = []
        limit = 600 if args.task == "flat" else env.max_episode_steps
        for step in range(1, limit + 1):
            action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
            obs, _, done, timeout, info = env.step(action)
            speeds.append(info.get("world_velocity", info["base_linear_velocity"])[0])
            if args.gui:
                if env.viewer_closed:
                    return
                time.sleep(max(0, start + step * env.control_dt - time.monotonic()))
            if done or timeout:
                break
        vx = np.mean(speeds)
        passed = (step == limit and not done and not timeout and abs(vx - .30) < .05
                  if args.task == "flat" else info["is_success"])
        print(f"{args.task}  time={step * env.control_dt:.2f}s  vx={vx:.4f}m/s  "
              f"stairs={info.get('completed_steps', 0)}  success={passed}  "
              f"reasons={info['termination_reasons']}")
        if not passed:
            raise SystemExit(1)
    finally:
        vec.close()


if __name__ == "__main__":
    main()
