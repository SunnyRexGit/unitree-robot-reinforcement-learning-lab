"""All workers change stair height on the first success, once per vector step."""
from stable_baselines3.common.vec_env import VecEnvWrapper


class StairCurriculum(VecEnvWrapper):
    def __init__(self, env, levels):
        super().__init__(env)
        self.levels = levels
        self.level = 0
        self.replay_success = False

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        won = any(info["is_success"] for info in infos) or self.replay_success
        self.replay_success = False
        if won and self.level+1 < len(self.levels):
            self.level += 1
            # SB3 already reset finished episodes. Mark other workers as truncated
            # and bootstrap from their last old-level observation before resetting.
            for i,info in enumerate(infos):
                if not dones[i]:
                    info.update({"terminal_observation":obs[i].copy(), "TimeLimit.truncated":True})
                    dones[i] = True
                info["advanced_to"] = self.level
            self.venv.env_method("set_level", self.level)
            obs = self.reset()
        return obs,rewards,dones,infos
