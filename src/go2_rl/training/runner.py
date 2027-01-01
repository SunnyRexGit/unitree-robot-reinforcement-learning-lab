"""PPO with deterministic checks on a separate trot or uphill environment."""
import argparse
from functools import partial
import json
from pathlib import Path
import shutil
from time import monotonic

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from go2_rl.envs.stairs import StairEnv
from go2_rl.terrains.curriculum import StairCurriculum
from go2_rl.terrains.generator import stair_course
from go2_rl.envs.trot import TrotEnv
from go2_rl.envs.course import CourseEnv
from go2_rl.utils.config import load_config, project_path


def transfer_policy(model, norm, checkpoint, stairs=False):
    """Preserve the previous actor and critic, padding new input columns with zeros."""
    old_dim, new_dim = (49, 53) if stairs else (47, 49)
    prior = partial(CourseEnv, terrain="slope") if stairs else TrotEnv
    source = PPO.load(checkpoint/"policy.zip", device=model.device)
    old = VecNormalize.load(checkpoint/"vecnormalize.pkl", DummyVecEnv([prior]))
    try:
        if old.observation_space.shape != (old_dim,) or norm.observation_space.shape != (new_dim,):
            raise ValueError("Unexpected transfer dimensions")
        norm.obs_rms.mean[:old_dim] = old.obs_rms.mean
        norm.obs_rms.var[:old_dim] = old.obs_rms.var
        norm.obs_rms.count = old.obs_rms.count
        if stairs:
            norm.obs_rms.mean[49:] = .5
            norm.obs_rms.var[49:] = .25
        else:
            norm.obs_rms.var[47:] = np.square([0.20, 0.25])
        weights = source.policy.state_dict()
        for branch in ("policy_net", "value_net"):
            key = f"mlp_extractor.{branch}.0.weight"
            weights[key] = torch.nn.functional.pad(weights[key], (0, new_dim-old_dim))
        model.policy.load_state_dict(weights)
        # Check both branches before any update, with nonzero path errors.
        sample = np.linspace(-.3, .3, new_dim, dtype=np.float32)
        with torch.no_grad():
            before = source.policy(torch.as_tensor(old.normalize_obs(sample[:old_dim])[None], device=model.device),
                                   deterministic=True)
            after = model.policy(torch.as_tensor(norm.normalize_obs(sample)[None], device=model.device),
                                 deterministic=True)
            for a, b in zip(before[:2], after[:2]):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        if stairs:
            # The old command was constant at 0.3 m/s. Center the new fixed command
            # at zero as well instead of feeding a saturated normalized input.
            norm.obs_rms.mean[30] = norm.venv.get_attr("command_target_scaled")[0]
    finally:
        old.close()


def replay(model, norm, env, folder):
    obs, _ = env.reset(seed=123, options={"randomize": False})
    stats = []
    stairs = isinstance(env, StairEnv)
    uphill = stairs or (isinstance(env, CourseEnv) and env.course.kind == "slope")
    ascent_reward = 0.
    errors = []
    tmp = folder / "rendering.mp4"
    with imageio.get_writer(tmp, fps=25, codec="libx264", macro_block_size=1,
                            ffmpeg_log_level="error") as video:
        for i in range(env.max_episode_steps if uphill else 250):
            action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
            obs, _, done, timeout, info = env.step(action)
            vx = info.get("world_velocity", info["base_linear_velocity"])[0]
            if uphill:
                lateral = info["lateral_error_m"]
                yaw = np.degrees(info["heading_error_rad"])
                errors.append((abs(lateral), abs(yaw)))
            ascent_reward += info["reward_terms"].get("height_gain", 0.) + info["reward_terms"].get("ramp_gain",0.)
            stats.append((vx, abs(vx-env.command[0]), info["match"], info["match"] == 1., info["tilt_deg"]))
            if i % 2 == 0:
                frame = env.render()
                cv2.rectangle(frame, (0, 0), (640, 64), (24, 28, 37), -1)
                cv2.putText(frame, f'{folder.name} steps   t={env.data.time:.2f}s   vx={vx:.2f} m/s',
                            (12, 20), 0, .46 if uphill else .55, (240, 244, 248), 1, cv2.LINE_AA)
                if uphill:
                    cv2.putText(frame, f"y {lateral:+.2f} m  yaw {yaw:+.1f} deg",
                                (386, 18), 0, .45, (240,244,248), 1, cv2.LINE_AA)
                    cv2.putText(frame, f"Peak {info['best_height_m']:.2f}/{env.course.height:.2f} m",
                                (432, 42), 0, .55, (60,222,158), 1, cv2.LINE_AA)
                if stairs:
                    cv2.putText(frame, f"{info['rise_cm']} cm  {info['completed_steps']}/{info['steps']} stairs",
                                (432, 59), 0, .5, (240,244,248), 1, cv2.LINE_AA)
                for row, key in enumerate(["desired", "contacts"]):
                    y = 36 + 19 * row
                    cv2.putText(frame, ("Target", "Actual")[row], (12, y+4), 0, .45, (240,244,248), 1)
                    for j, leg in enumerate(["FR","FL","RR","RL"]):
                        x = 105 + j * 88
                        cv2.circle(frame, (x,y), 6, (60,222,158) if info[key][j] else (90,97,111), -1)
                        cv2.putText(frame, leg, (x+12,y+5), 0, .45, (240,244,248), 1)
                video.append_data(frame)
            if done or timeout:
                break
    tmp.replace(folder / "replay.mp4")
    result = dict(zip(["vx","speed_mae","match","exact","tilt_deg"],np.mean(stats,axis=0).tolist()))
    result.update(seconds=len(stats)*env.control_dt, failed=bool(info["termination_reasons"]),
                  reasons=info["termination_reasons"])
    if uphill:
        result.update(mean_abs_y_m=float(np.mean(errors, axis=0)[0]),
                      max_abs_y_m=float(np.max(errors, axis=0)[0]),
                      mean_abs_yaw_deg=float(np.mean(errors, axis=0)[1]))
        result.update(success=info["is_success"], failed=not info["is_success"], timeout=timeout,
                      best_height_m=info["best_height_m"], height_reward=ascent_reward)
        if "milestone" in info:
            result.update(milestone=info["milestone"],peak_x_m=info["peak_x_m"],hold_steps=info["hold_steps"])
        if stairs:
            result.update({k: info[k] for k in ("level","rise_cm","steps","completed_steps",
                                               "rear_peak_lift_m","rear_crossings","rear_stable_treads")})
            print(f"楼梯 {info['rise_cm']} cm | 完成 {info['completed_steps']}/{info['steps']} 级")
        print(f"最高地面 {info['best_height_m']:.3f} m | 高度奖励 {ascent_reward:.2f} | 登顶 {info['is_success']}")
    (folder/"metrics.json").write_text(json.dumps(result,indent=2))
    print(f"回放 {folder.name} | {result['seconds']:.2f}s | 前进 {result['vx']:.3f} m/s | "
          f"逐脚匹配 {result['match']:.1%} | 四脚全匹配 {result['exact']:.1%} | "
          f"终止 {result['reasons']} | {folder/'replay.mp4'}", flush=True)


    return result


class Checks(BaseCallback):
    def __init__(self, root, total, interval, env, curriculum=None):
        self.curriculum = curriculum
        super().__init__()
        self.root, self.total, self.interval, self.env = root, total, interval, env
        self.start = monotonic()
        self.window = []

    def save_check(self):
        folder = self.root / f"{self.model.num_timesteps:07d}"
        folder.mkdir()
        self.model.save(folder/"policy")
        self.training_env.save(folder/"vecnormalize.pkl")
        print(f"已保存 {folder}，正在生成独立回放", flush=True)
        if self.curriculum:
            self.env.set_level(self.curriculum.level)
        result = replay(self.model, self.training_env, self.env, folder)
        if self.curriculum and result["success"]:
            self.curriculum.replay_success = True

    def _on_step(self):
        n = self.num_timesteps
        if self.curriculum and "advanced_to" in self.locals["infos"][0]:
            level = self.curriculum.level
            print(f"第 {n} 步首次登顶，升级到 {self.curriculum.levels[level]}", flush=True)
            with (self.root/"promotions.jsonl").open("a") as stream:
                print(json.dumps(dict(timesteps=n,level=level,**self.curriculum.levels[level])),file=stream)
        self.window.extend((x.get("world_velocity", x["base_linear_velocity"])[0], x["match"], bool(x["termination_reasons"]))
                           for x in self.locals["infos"])
        if n % 2000 == 0 or n == self.total:
            vx, match, falls = np.mean(self.window,axis=0)
            rate = n / (monotonic()-self.start)
            label = ""
            if self.curriculum:
                label = f"{self.curriculum.levels[self.curriculum.level]['rise']*100:.0f}cm 楼梯 | "
            print(f"{label}{n:>7}/{self.total} {n/self.total:6.2%} | {rate:.0f} 步/s | "
                  f"采样 vx {vx:.3f} | 匹配 {match:.1%} | 失败 {round(falls*len(self.window))} | "
                  f"预计剩余 {(self.total-n)/rate/60:.1f} 分钟",flush=True)
            self.window.clear()
        if n % self.interval == 0 and n < self.total:
            self.save_check()
        return True


def learn_exact(model, checks, total, count):
    # SB3 normally rounds up to a full rollout. Shorten only the final rollout.
    remainder = total % (count*model.n_steps)
    if total > remainder:
        model.learn(total-remainder,callback=checks)
    if remainder:
        model.n_steps = remainder//count
        model.rollout_buffer.buffer_size = model.n_steps
        model.rollout_buffer.reset()
        model.learn(remainder,callback=checks,reset_num_timesteps=(total == remainder))
    assert model.num_timesteps == total
    checks.save_check()
    print(f"训练结束，已完成 {total} 步。",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--terrain", choices=["flat", "slope", "stairs", "mixed", "route"], default="flat")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stairs = args.terrain == "stairs"
    uphill = args.terrain == "slope"
    cfg = load_config("configs/training.yaml" if args.terrain == "flat" else f"configs/training_{args.terrain}.yaml")
    if args.terrain == "route":
        from go2_rl.training.route import train_route
        return train_route(cfg,args.smoke)
    if args.terrain == "mixed":
        from go2_rl.training.mixed import train_mixed
        return train_mixed(cfg, args.smoke)
    factory = partial(CourseEnv, terrain="slope") if uphill else TrotEnv
    if stairs:
        factory = StairEnv
    root = project_path("runs") / (cfg["task"] + ("_smoke" if args.smoke else ""))
    root.mkdir(exist_ok=False)
    shutil.copytree(project_path("configs"), root/"configs")
    total = 2304 if args.smoke else cfg["total_timesteps"]
    interval = 2048 if args.smoke else cfg["checkpoint_interval"]
    count = cfg["parallel_environments"]
    assert total % count == interval % count == 0
    torch.set_num_threads(1)
    print(f"Go2 {args.terrain} | {root} | {total} 步 | 每 {interval} 步回放 | {count} 个进程",flush=True)
    env = factory(render_mode="rgb_array")
    workers = SubprocVecEnv([factory]*count, start_method="spawn")
    curriculum = StairCurriculum(workers, cfg["levels"]) if stairs else None
    norm = VecNormalize(curriculum if stairs else workers, norm_obs=True, norm_reward=True, gamma=cfg["ppo"]["gamma"])
    try:
        model = PPO("MlpPolicy", norm, seed=cfg["seed"], policy_kwargs={"net_arch":cfg["network"]},
                    tensorboard_log=str(root/"tensorboard"), **cfg["ppo"])
        if uphill or stairs:
            checkpoint = project_path(cfg["initial_checkpoint"])
            transfer_policy(model, norm, checkpoint, stairs)
            if stairs:
                for index in range(len(cfg["levels"])):
                    shutil.copy2(stair_course(index).path, root)
            else:
                shutil.copy2(env.course.path, root)
            print(f"已加载 {checkpoint}，Actor/Critic {model.observation_space.shape[0]} 维迁移核对通过，开始独立计步。", flush=True)
        checks = Checks(root, total, interval, env, curriculum)
        learn_exact(model, checks, total, count)
    finally:
        norm.close()
        env.close()
