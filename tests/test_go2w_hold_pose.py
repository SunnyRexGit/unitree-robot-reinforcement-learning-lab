"""
test_go2w_hold_pose.py

作用：
1. 加载 Unitree Go2W 的 MuJoCo XML 模型
2. 读取初始关节角度作为目标姿态
3. 使用一个简单的 PD 控制器尝试保持姿态
4. 观察机器人是否能比“完全无控制”更稳定

这个脚本不是强化学习。
它只是为了验证：
- 当前模型的 actuator 能否用于姿态保持
- 当前初始姿态是否合理
- PD 控制大致需要多大的 kp/kd

运行：
.venv/bin/python tests/test_go2w_hold_pose.py
"""

import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


# ============================================================
# 1. XML 路径
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
XML_PATH = PROJECT_ROOT / "unitree_mujoco/unitree_robots/go2w/scene.xml"


# ============================================================
# 2. 加载模型
# ============================================================

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

print("模型加载成功")
print(f"nq = {model.nq}")
print(f"nv = {model.nv}")
print(f"nu = {model.nu}")
print(f"nkey = {model.nkey}")


# ============================================================
# 3. 初始化姿态
# ============================================================

# 如果 XML 有 keyframe，就用第 0 个 keyframe 初始化。
# 如果没有，就用默认姿态。
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    print("使用 keyframe[0] 初始化")
else:
    mujoco.mj_resetData(model, data)
    print("使用默认姿态初始化")

mujoco.mj_forward(model, data)


# ============================================================
# 4. 找出被 actuator 控制的 joint
# ============================================================

# actuator_trnid[i, 0] 通常表示第 i 个 actuator 绑定的 joint_id。
# 注意：对常规 joint actuator 成立；如果模型里有特殊 actuator，后面再细调。
actuator_joint_ids = []

for actuator_id in range(model.nu):
    joint_id = int(model.actuator_trnid[actuator_id, 0])
    actuator_joint_ids.append(joint_id)

    actuator_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
    joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)

    if actuator_name is None:
        actuator_name = "(unnamed actuator)"
    if joint_name is None:
        joint_name = "(unnamed joint)"

    print(f"ctrl[{actuator_id:2d}] -> actuator={actuator_name:25s} joint={joint_name}")


#  ============================================================
# 5. 读取初始目标关节角，并手动修改后腿 thigh 角度
# ============================================================

# target_qpos 的长度等于 actuator 数量。
# target_qpos[i] 表示第 i 个 actuator 对应关节的目标角度。
#
# 注意：
# 这里不能直接写 np.zeros(model.nu)。
# 如果全部写 0，就等于强行让所有关节回到 0 rad，
# 这通常不是机器人的自然站立姿态，容易导致摔倒或抽搐。
target_qpos = np.zeros(model.nu)

# 先把每个 actuator 当前绑定关节的 qpos 读取出来，
# 作为默认目标角度。
for actuator_id, joint_id in enumerate(actuator_joint_ids):

    # 找到该 joint 在 qpos 数组里的索引。
    qpos_addr = int(model.jnt_qposadr[joint_id])

    # 当前 reset 后的关节角度，作为默认目标角。
    target_qpos[actuator_id] = data.qpos[qpos_addr]


# ============================================================
# 5.1 手动指定 RL_thigh 和 RR_thigh 的目标角度
# ============================================================

# 你的观察是：
# RL_thigh 和 RR_thigh 保持在 1.0 rad 附近时，
# 机器人可能不容易往后倒。
#
# 这里设置的是“目标关节角”，单位是 rad。
# 1.0 rad 大约是 57.3 度。
manual_joint_targets = {
    "RL_thigh": 0.8,
    "RR_thigh": 0.8,
}

# 遍历所有 actuator，找到 actuator 绑定的 joint 名称。
for actuator_id, joint_id in enumerate(actuator_joint_ids):

    joint_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_id
    )

    if joint_name is None:
        continue

    # 检查这个 joint 是否是我们想手动修改的关节。
    for keyword, target_angle in manual_joint_targets.items():

        if keyword in joint_name:

            # 找到 joint 在 qpos 里的索引。
            qpos_addr = int(model.jnt_qposadr[joint_id])

            # 修改 PD 控制器的目标角度。
            target_qpos[actuator_id] = target_angle

            # 同时把当前初始姿态也改成这个角度。
            # 这样可以避免一开始 current_qpos 和 target_qpos 差太大，
            # 导致 PD 控制器瞬间输出很大的力矩。
            data.qpos[qpos_addr] = target_angle

            print(
                f"手动设置 {joint_name}: "
                f"target_qpos[{actuator_id}] = {target_angle:.3f} rad, "
                f"data.qpos[{qpos_addr}] = {target_angle:.3f} rad"
            )

# 修改 data.qpos 后，需要重新 forward，
# 让 MuJoCo 根据新的姿态重新计算内部状态。
mujoco.mj_forward(model, data)


# ============================================================
# 6. PD 控制参数
# ============================================================

# kp 越大，越努力回到目标角度，但太大会抖。
# kd 越大，阻尼越强，但太大会动作迟钝。
#
# 初始建议：
# - 关节：kp 20~60，kd 0.5~2
# - 轮子：可能不适合位置保持，后面需要单独处理
kp = 30
kd = 1

# 控制缩放系数。
# 如果机器人抖得厉害，先把它调小。
ctrl_scale = 1.0


# ============================================================
# 7. PD 控制函数
# ============================================================

def apply_pd_control():
    """
    根据当前关节角度和目标关节角度，计算 PD 控制量。

    PD 公式：
    torque = kp * (target_position - current_position) - kd * current_velocity

    这里把计算结果写入 data.ctrl。
    """

    for actuator_id, joint_id in enumerate(actuator_joint_ids):
        qpos_addr = int(model.jnt_qposadr[joint_id])
        qvel_addr = int(model.jnt_dofadr[joint_id])

        current_qpos = data.qpos[qpos_addr]
        current_qvel = data.qvel[qvel_addr]

        position_error = target_qpos[actuator_id] - current_qpos

        ctrl = kp * position_error - kd * current_qvel
        ctrl = ctrl * ctrl_scale

        # 限制到 actuator 允许范围，避免控制过大
        ctrl_min = model.actuator_ctrlrange[actuator_id, 0]
        ctrl_max = model.actuator_ctrlrange[actuator_id, 1]
        ctrl = np.clip(ctrl, ctrl_min, ctrl_max)

        data.ctrl[actuator_id] = ctrl


# ============================================================
# 8. 打开 viewer 运行
# ============================================================

with mujoco.viewer.launch_passive(model, data) as viewer:
    print("viewer 已打开，开始 PD 姿态保持测试")
    print("观察重点：机器人是否比无控制时更稳定，是否明显减少抽搐")

    start_time = time.time()

    while viewer.is_running() and time.time() - start_time < 30.0:
        apply_pd_control()
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.002)

print("PD 姿态保持测试结束")
