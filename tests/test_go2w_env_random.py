import time
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.go2w_pd_env import UnitreeGo2WEnvPD


XML_PATH = PROJECT_ROOT / "unitree_mujoco/unitree_robots/go2w/scene.xml"


def main():
    env = UnitreeGo2WEnvPD(
        xml_path=str(XML_PATH),
        render_mode="human",
        frame_skip=5,
    )

    obs, info = env.reset()

    print("PD 环境 reset 成功")
    print(f"obs shape = {obs.shape}")
    print(f"action shape = {env.action_space.shape}")

    for step in range(2000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        if step % 50 == 0:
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
