from pathlib import Path
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.go2w_pd_env import UnitreeGo2WEnvPD


XML_PATH = PROJECT_ROOT / "unitree_mujoco/unitree_robots/go2w/scene.xml"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "ppo_go2w_pd"


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    env = UnitreeGo2WEnvPD(
        xml_path=str(XML_PATH),
        render_mode=None,
        frame_skip=5,
    )

    check_env(env, warn=True)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        n_steps=1024,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
    )

    model.learn(total_timesteps=20_000)
    model.save(str(MODEL_PATH))
    env.close()

    print(f"PD 版 Go2W PPO 测试训练完成，模型已保存到 {MODEL_PATH}.zip")


if __name__ == "__main__":
    main()
