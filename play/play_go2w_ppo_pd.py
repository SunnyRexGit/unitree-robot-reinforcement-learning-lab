import time
from pathlib import Path
import sys

from stable_baselines3 import PPO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.go2w_pd_env import UnitreeGo2WEnvPD


XML_PATH = PROJECT_ROOT / "unitree_mujoco/unitree_robots/go2w/scene.xml"
MODEL_PATH = PROJECT_ROOT / "models/ppo_go2w_pd"
MODEL_ZIP = MODEL_PATH.with_suffix(".zip")


def main():
    if not MODEL_ZIP.exists():
        raise FileNotFoundError(
            f"找不到模型文件：{MODEL_ZIP}\n"
            "请先运行：.venv/bin/python training/train_go2w_ppo_pd.py"
        )

    env = UnitreeGo2WEnvPD(
        xml_path=str(XML_PATH),
        render_mode="human",
        frame_skip=5,
    )

    model = PPO.load(str(MODEL_PATH))
    obs, info = env.reset()

    for step in range(3000):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        if step % 100 == 0:
            print(
                f"step={step:4d}, "
                f"reward={reward:8.3f}, "
                f"vx={info['forward_velocity']:8.3f}, "
                f"upright={info['upright']:6.3f}, "
                f"fallen={info['fallen']}"
            )

        if terminated or truncated:
            print("机器人摔倒，reset。")
            obs, info = env.reset()

        time.sleep(0.01)

    env.close()


if __name__ == "__main__":
    main()
