from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces


class UnitreeGo2WEnvPD(gym.Env):
    """
    Unitree Go2W 的 PD 控制版 Gymnasium 环境。

    旧版：
        PPO action -> 直接 data.ctrl

    新版：
        PPO action -> 目标关节角增量 -> PD 控制器 -> data.ctrl
    """

    metadata = {
        "render_modes": ["human"],
        "render_fps": 60,
    }

    def __init__(
        self,
        xml_path: str,
        render_mode: str | None = None,
        frame_skip: int = 5,
    ):
        super().__init__()

        # ============================================================
        # 1. 基础参数
        # ============================================================

        self.xml_path = Path(xml_path)

        if not self.xml_path.exists():
            raise FileNotFoundError(f"找不到 XML 文件：{self.xml_path}")

        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.viewer = None

        # ============================================================
        # 2. 加载 MuJoCo 模型
        # ============================================================

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.num_actuators = self.model.nu

        if self.num_actuators <= 0:
            raise ValueError("模型没有 actuator，无法训练。")

        # ============================================================
        # 3. PD 控制参数
        # ============================================================

        # 这组参数来自 test_go2w_hold_pose.py 的站姿保持思路。
        # 如果后续训练中仍然抖，可以先降低 kp 或 ctrl_scale。
        self.kp = 20.0
        self.kd = 1.0
        self.ctrl_scale = 0.5

        # PPO 输出动作的角度增量范围。
        # action = 1 表示目标角在默认姿态上增加 0.25 rad。
        # action = -1 表示目标角在默认姿态上减少 0.25 rad。
        self.action_angle_scale = 0.25

        # ============================================================
        # 4. action_space
        # ============================================================

        # PPO 仍然输出 model.nu 维动作。
        # 但现在 action 不再是力矩，而是“目标关节角增量”。
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_actuators,),
            dtype=np.float32,
        )

        # ============================================================
        # 5. actuator 控制范围
        # ============================================================

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        for i in range(self.num_actuators):
            if self.ctrl_low[i] == self.ctrl_high[i]:
                self.ctrl_low[i] = -1.0
                self.ctrl_high[i] = 1.0

        # ============================================================
        # 6. 建立 actuator -> joint 映射
        # ============================================================

        self.actuator_joint_ids = []
        self.actuator_qpos_ids = []
        self.actuator_qvel_ids = []
        self.is_wheel_actuator = []

        wheel_keywords = ["wheel", "Wheel"]

        for actuator_id in range(self.num_actuators):

            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            self.actuator_joint_ids.append(joint_id)

            joint_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_id,
            )

            actuator_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_id,
            )

            if joint_name is None:
                joint_name = f"joint_{joint_id}"

            if actuator_name is None:
                actuator_name = f"actuator_{actuator_id}"

            qpos_id = int(self.model.jnt_qposadr[joint_id])
            qvel_id = int(self.model.jnt_dofadr[joint_id])

            self.actuator_qpos_ids.append(qpos_id)
            self.actuator_qvel_ids.append(qvel_id)

            is_wheel = any(k in joint_name for k in wheel_keywords) or \
                       any(k in actuator_name for k in wheel_keywords)

            self.is_wheel_actuator.append(is_wheel)

            print(
                f"ctrl[{actuator_id:2d}] -> actuator={actuator_name:25s} "
                f"joint={joint_name:25s} "
                f"qpos[{qpos_id:2d}] qvel[{qvel_id:2d}] "
                f"is_wheel={is_wheel}"
            )

        self.actuator_joint_ids = np.array(self.actuator_joint_ids, dtype=np.int32)
        self.actuator_qpos_ids = np.array(self.actuator_qpos_ids, dtype=np.int32)
        self.actuator_qvel_ids = np.array(self.actuator_qvel_ids, dtype=np.int32)
        self.is_wheel_actuator = np.array(self.is_wheel_actuator, dtype=bool)

        # ============================================================
        # 7. 初始化默认站立目标角
        # ============================================================

        self.default_joint_targets = np.zeros(self.num_actuators, dtype=np.float32)
        self._reset_to_default_pose()
        self._build_default_joint_targets()

        # ============================================================
        # 8. observation_space
        # ============================================================

        sample_obs = self._get_obs()

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=sample_obs.shape,
            dtype=np.float32,
        )

        print("UnitreeGo2WEnvPD 初始化完成。")
        print(f"observation 维度: {sample_obs.shape[0]}")
        print(f"action 维度: {self.action_space.shape[0]}")

    def _reset_to_default_pose(self):
        """
        使用 keyframe 或默认 XML 状态初始化。
        然后手动设置 RL_thigh / RR_thigh 角度。
        """

        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)

        manual_joint_targets = {
            "RL_thigh": 1.0,
            "RR_thigh": 1.0,
        }

        for joint_id in range(self.model.njnt):

            joint_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_id,
            )

            if joint_name is None:
                continue

            for keyword, target_angle in manual_joint_targets.items():

                if keyword in joint_name:

                    qpos_id = int(self.model.jnt_qposadr[joint_id])
                    self.data.qpos[qpos_id] = target_angle

                    print(
                        f"reset 姿态设置：{joint_name} "
                        f"qpos[{qpos_id}] = {target_angle:.3f} rad"
                    )

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

    def _build_default_joint_targets(self):
        """
        把 reset 后的当前关节角作为默认目标角。
        """

        for actuator_id in range(self.num_actuators):

            qpos_id = self.actuator_qpos_ids[actuator_id]
            self.default_joint_targets[actuator_id] = self.data.qpos[qpos_id]

        print("默认目标关节角 default_joint_targets 已建立。")

    def _get_obs(self) -> np.ndarray:
        """
        获取当前观测。
        """

        obs = np.concatenate(
            [
                self.data.qpos.copy(),
                self.data.qvel.copy(),
                self.data.ctrl.copy(),
                self.default_joint_targets.copy(),
            ]
        )

        return obs.astype(np.float32)

    def _get_upright_value(self) -> float:
        """
        用 base 四元数估计机身朝上程度。
        """

        if self.model.nq < 7:
            return 1.0

        qw, qx, qy, qz = self.data.qpos[3:7]

        upright = 1.0 - 2.0 * (qx * qx + qy * qy)

        return float(upright)

    def _is_fallen(self) -> bool:
        """
        判断机器人是否摔倒。
        """

        base_height = float(self.data.qpos[2]) if self.model.nq >= 3 else 1.0
        upright = self._get_upright_value()

        too_low = base_height < 0.12
        too_tilted = upright < 0.2

        return bool(too_low or too_tilted)

    def _apply_pd_control(self, action: np.ndarray):
        """
        根据 PPO action 计算目标关节角，再通过 PD 输出 data.ctrl。

        action 的含义：
        action[i] = 第 i 个 actuator 的目标关节角增量，范围 [-1, 1]

        target_angle = default_angle + action[i] * action_angle_scale
        """

        action = np.clip(action, -1.0, 1.0)

        self.data.ctrl[:] = 0.0

        for actuator_id in range(self.num_actuators):

            qpos_id = self.actuator_qpos_ids[actuator_id]
            qvel_id = self.actuator_qvel_ids[actuator_id]

            current_qpos = float(self.data.qpos[qpos_id])
            current_qvel = float(self.data.qvel[qvel_id])

            default_target = float(self.default_joint_targets[actuator_id])

            # 轮子暂时不做位置 PD。
            # 后面可以单独把轮子改成速度控制。
            if self.is_wheel_actuator[actuator_id]:
                target_qpos = default_target
            else:
                target_qpos = default_target + float(action[actuator_id]) * self.action_angle_scale

            position_error = target_qpos - current_qpos

            ctrl = self.kp * position_error - self.kd * current_qvel
            ctrl = ctrl * self.ctrl_scale

            ctrl = np.clip(
                ctrl,
                self.ctrl_low[actuator_id],
                self.ctrl_high[actuator_id],
            )

            self.data.ctrl[actuator_id] = ctrl

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._reset_to_default_pose()
        self._build_default_joint_targets()

        obs = self._get_obs()

        info = {
            "reset_used_keyframe": self.model.nkey > 0,
        }

        return obs, info

    def step(self, action):
        """
        执行一个环境步。
        """

        x_before = float(self.data.qpos[0]) if self.model.nq >= 1 else 0.0

        for _ in range(self.frame_skip):

            self._apply_pd_control(action)
            mujoco.mj_step(self.model, self.data)

        x_after = float(self.data.qpos[0]) if self.model.nq >= 1 else 0.0

        dt = self.model.opt.timestep * self.frame_skip
        forward_velocity = (x_after - x_before) / dt

        upright = self._get_upright_value()
        fallen = self._is_fallen()

        forward_reward = forward_velocity
        upright_reward = 0.5 * upright
        alive_bonus = 0.5
        action_cost = 0.01 * float(np.sum(np.square(action)))

        reward = forward_reward + upright_reward + alive_bonus - action_cost

        terminated = fallen
        truncated = False

        obs = self._get_obs()

        info = {
            "x_position": x_after,
            "forward_velocity": forward_velocity,
            "upright": upright,
            "fallen": fallen,
            "forward_reward": forward_reward,
            "upright_reward": upright_reward,
            "alive_bonus": alive_bonus,
            "action_cost": action_cost,
        }

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return None

        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self.viewer.sync()

        return None

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
