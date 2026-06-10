"""
test_go2w_wheel_forward.py

作用：
1. 加载 Unitree Go2W MuJoCo 模型
2. 用 PD 控制保持站立姿态
3. 单独给轮子 actuator 一个固定控制输入
4. 测试机器人能否在站稳的基础上向前滚动

这个脚本不是强化学习。
它是为了验证：
- 哪些 actuator 是轮子
- 轮子控制方向是否正确
- 站立 PD + 轮子控制是否能产生前进运动
"""

import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer


# ============================================================
# 1. XML 路径
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
XML_PATH = PROJECT_ROOT / "unitree_mujoco/unitree_robots/go2w/scene.xml"


# ============================================================
# 2. 姿态控制参数
# ============================================================

# 腿部 PD 参数。
# 如果机器人抖，降低 KP 或提高 KD。
# 如果机器人太软，适当提高 KP。
KP = 20.0
KD = 1.0
CTRL_SCALE = 0.5

# 你已经验证过比较稳的后腿 thigh 目标角。
MANUAL_JOINT_TARGETS = {
    "RL_thigh": 1.0,
    "RR_thigh": 1.0,
}

# 轮子关键词。
# 如果 actuator 或 joint 名称包含这些词，就认为它是轮子。
WHEEL_KEYWORDS = ["wheel", "Wheel"]

# 轮子控制输入。
#
# 先从很小的值开始。
# 如果方向反了，就改成负数。
# 如果不动，可以逐步增大。
WHEEL_CTRL_VALUE = 0.5

# 运行时间。
RUN_TIME = 30.0

# viewer 放慢显示。
SLEEP_TIME = 0.002


# ============================================================
# 3. 加载模型
# ============================================================

if not XML_PATH.exists():
    raise FileNotFoundError(f"找不到 XML 文件：{XML_PATH}")

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

print("模型加载成功")
print(f"nq = {model.nq}")
print(f"nv = {model.nv}")
print(f"nu = {model.nu}")
print(f"nkey = {model.nkey}")


# ============================================================
# 4. 初始化姿态
# ============================================================

if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    print("使用 keyframe[0] 初始化")
else:
    mujoco.mj_resetData(model, data)
    print("使用默认姿态初始化")


# ============================================================
# 5. 手动设置更稳定的后腿 thigh 姿态
# ============================================================

for joint_id in range(model.njnt):

    joint_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_id,
    )

    if joint_name is None:
        continue

    for keyword, target_angle in MANUAL_JOINT_TARGETS.items():

        if keyword in joint_name:

            qpos_id = int(model.jnt_qposadr[joint_id])

            data.qpos[qpos_id] = target_angle

            print(
                f"手动设置初始姿态：{joint_name} "
                f"qpos[{qpos_id}] = {target_angle:.3f} rad"
            )

# 初始速度和控制清零。
data.qvel[:] = 0.0
data.ctrl[:] = 0.0

mujoco.mj_forward(model, data)


# ============================================================
# 6. 建立 actuator 信息
# ============================================================

actuator_info = []

print("\n==============================")
print("Actuator 映射")
print("==============================")

for actuator_id in range(model.nu):

    actuator_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_id,
    )

    if actuator_name is None:
        actuator_name = f"actuator_{actuator_id}"

    joint_id = int(model.actuator_trnid[actuator_id, 0])

    joint_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_id,
    )

    if joint_name is None:
        joint_name = f"joint_{joint_id}"

    qpos_id = int(model.jnt_qposadr[joint_id])
    qvel_id = int(model.jnt_dofadr[joint_id])

    ctrl_min = float(model.actuator_ctrlrange[actuator_id, 0])
    ctrl_max = float(model.actuator_ctrlrange[actuator_id, 1])

    is_wheel = any(k in actuator_name for k in WHEEL_KEYWORDS) or \
               any(k in joint_name for k in WHEEL_KEYWORDS)

    actuator_info.append(
        {
            "actuator_id": actuator_id,
            "actuator_name": actuator_name,
            "joint_id": joint_id,
            "joint_name": joint_name,
            "qpos_id": qpos_id,
            "qvel_id": qvel_id,
            "ctrl_min": ctrl_min,
            "ctrl_max": ctrl_max,
            "is_wheel": is_wheel,
        }
    )

    print(
        f"ctrl[{actuator_id:2d}] -> actuator={actuator_name:25s} "
        f"joint={joint_name:25s} "
        f"qpos[{qpos_id:2d}] qvel[{qvel_id:2d}] "
        f"range=[{ctrl_min:7.2f}, {ctrl_max:7.2f}] "
        f"is_wheel={is_wheel}"
    )


# ============================================================
# 7. 记录腿部默认目标角
# ============================================================

# 对每个 actuator，记录 reset 后对应 joint 的 qpos。
# 腿部关节会被 PD 控制保持在这个目标角。
target_qpos = np.zeros(model.nu)

for item in actuator_info:

    actuator_id = item["actuator_id"]
    qpos_id = item["qpos_id"]

    target_qpos[actuator_id] = data.qpos[qpos_id]


# ============================================================
# 8. 控制函数
# ============================================================

def apply_stand_and_wheel_control():
    """
    同时做两件事：

    1. 腿部关节：
       用 PD 控制保持 target_qpos

    2. 轮子关节：
       直接给固定控制输入 WHEEL_CTRL_VALUE
    """

    data.ctrl[:] = 0.0

    for item in actuator_info:

        actuator_id = item["actuator_id"]
        qpos_id = item["qpos_id"]
        qvel_id = item["qvel_id"]
        ctrl_min = item["ctrl_min"]
        ctrl_max = item["ctrl_max"]
        is_wheel = item["is_wheel"]

        if is_wheel:
            # 轮子直接给固定控制输入。
            # 如果方向不对，改 WHEEL_CTRL_VALUE 的正负号。
            ctrl = WHEEL_CTRL_VALUE
        else:
            # 腿部关节用 PD 保持站姿。
            current_qpos = float(data.qpos[qpos_id])
            current_qvel = float(data.qvel[qvel_id])

            target = float(target_qpos[actuator_id])

            position_error = target - current_qpos

            ctrl = KP * position_error - KD * current_qvel
            ctrl = CTRL_SCALE * ctrl

        # 限制控制输入，避免超过 actuator 范围。
        ctrl = np.clip(ctrl, ctrl_min, ctrl_max)

        data.ctrl[actuator_id] = ctrl


# ============================================================
# 9. 运行 viewer
# ============================================================

with mujoco.viewer.launch_passive(model, data) as viewer:

    print("\nviewer 已打开")
    print("腿部使用 PD 保持站姿，轮子使用固定控制输入")
    print(f"WHEEL_CTRL_VALUE = {WHEEL_CTRL_VALUE}")
    print("观察重点：")
    print("1. 是否能站稳")
    print("2. 是否有向前/向后滚动趋势")
    print("3. 如果方向反了，就修改 WHEEL_CTRL_VALUE 的正负号")
    print("4. 如果不动，逐步增大 WHEEL_CTRL_VALUE\n")

    start_time = time.time()

    while viewer.is_running() and time.time() - start_time < RUN_TIME:

        apply_stand_and_wheel_control()

        mujoco.mj_step(model, data)

        viewer.sync()

        time.sleep(SLEEP_TIME)


print("轮子前进测试结束")
