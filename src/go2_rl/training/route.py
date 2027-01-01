"""Resume exp008 on one connected course. Counts refer to new transitions only."""
from functools import partial
import json
import shutil
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from go2_rl.envs.route import RouteEnv
from go2_rl.training.runner import Checks, learn_exact
from go2_rl.utils.config import project_path


class RouteChecks(Checks):
    def _on_step(self):
        if self.num_timesteps in (self.env.settings["phase_steps"],2*self.env.settings["phase_steps"]):
            print(f"起点概率调整至 {self.training_env.get_attr('phase_id')}",flush=True)
        for info in self.locals["infos"]:
            if info["is_success"]:
                print(f"全程通关 | {self.num_timesteps} 步 | {info['elapsed_steps']*self.env.control_dt:.2f} 秒",flush=True)
        return super()._on_step()


def evaluate(model, norm, env, root, trials=20):
    results = []
    for seed in range(1000,1000+trials):
        obs,_ = env.reset(seed=seed,options={"randomize":True,"start_kind":0})
        errors = []
        furthest = 0
        while True:
            obs,_,done,timeout,info = env.step(model.predict(norm.normalize_obs(obs),deterministic=True)[0])
            errors.append(abs(info["lateral_error_m"]))
            furthest = max(furthest,info["milestone"])
            if done or timeout:
                break
        result = dict(seed=seed, stage=furthest, steps=info["completed_steps"],
                      success=bool(info["is_success"]), seconds=len(errors)*env.control_dt,
                      mean_abs_y_m=float(np.mean(errors)), reasons=info["termination_reasons"])
        results.append(result)
        (root/"evaluation.json").write_text(json.dumps(results,indent=2))
        print(f"全程测试 {len(results)}/{trials} | {result}",flush=True)
    rate = np.mean([r["success"] for r in results])
    print(f"全程成功率 {rate:.1%}",flush=True)


def train_route(cfg, smoke):
    root = project_path("runs") / (cfg["task"] + ("_smoke" if smoke else ""))
    checkpoint = project_path(cfg["initial_checkpoint"])
    root.mkdir(exist_ok=False)
    shutil.copytree(project_path("configs"),root/"configs")
    count = cfg["parallel_environments"]
    total = 2048 if smoke else cfg["total_timesteps"]
    interval = 2048 if smoke else cfg["checkpoint_interval"]
    assert all(n % count == 0 for n in (total, interval, cfg["phase_steps"]))
    torch.set_num_threads(1)
    print(f"Go2 route | {total} 步 | 每 {interval} 步回放 | {count} 个环境",flush=True)
    workers = SubprocVecEnv([partial(RouteEnv,training=True)]*count,start_method="spawn")
    try:
        norm = VecNormalize.load(checkpoint/"vecnormalize.pkl",workers)
        norm.training = norm.norm_reward = True
        norm.gamma = cfg["ppo"]["gamma"]
        model = PPO.load(checkpoint/"policy.zip",env=norm,tensorboard_log=str(root/"tensorboard"),**cfg["ppo"])
        assert model.observation_space.shape==(53,) and model.policy.optimizer.state
        assert model.rollout_buffer.gamma == norm.gamma and model.rollout_buffer.buffer_size==cfg["ppo"]["n_steps"]
        print(f"恢复 {checkpoint} | 53 维 PPO | gamma {model.gamma} | lr {model.lr_schedule(1.)}",flush=True)
        with RouteEnv(render_mode="rgb_array") as env:
            shutil.copy2(env.course.path,root)
            checks = RouteChecks(root,total,interval,env)
            learn_exact(model,checks,total,count)
            if not smoke:
                evaluate(model,norm,env,root)
    finally:
        workers.close()
