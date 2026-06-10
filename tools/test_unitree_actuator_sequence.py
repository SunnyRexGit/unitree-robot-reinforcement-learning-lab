"""
test_unitree_actuator_sequence.py

作用：
1. 加载 Unitree MuJoCo XML 模型
2. 打开 MuJoCo viewer
3. 程序开始时只 reset 一次
4. 后面不再 reset
5. 按顺序依次测试 ctrl[0], ctrl[1], ctrl[2] ... ctrl[n]
6. 每次只驱动一个 actuator，其他 actuator 控制量置 0
7. 用于观察每个 actuator 分别控制哪个关节/轮子

运行示例：
.venv/bin/python tools/test_unitree_actuator_sequence.py unitree_mujoco/unitree_robots/go2w/scene.xml

注意：
这个脚本只是 actuator 通道测试。
它不是稳定控制器，也不是强化学习。
机器人可能会倒下、滑动、趴着动，这是正常的。
重点是看“当前 ctrl[i] 对应哪个关节/轮子在动”。
"""

import sys
import time

import numpy as np
import mujoco
import mujoco.viewer

from path_utils import DEFAULT_GO2W_XML, resolve_xml_path


# ============================================================
# 1. 读取命令行参数
# ============================================================

# 正确运行方式：
# .venv/bin/python tools/test_unitree_actuator_sequence.py xxx/scene.xml
if len(sys.argv) > 2:
    print("用法错误：最多提供一个 XML 文件路径。")
    print("示例：.venv/bin/python tools/test_unitree_actuator_sequence.py unitree_mujoco/unitree_robots/go2w/scene.xml")
    sys.exit(1)


# ============================================================
# 2. 检查 XML 文件是否存在
# ============================================================

xml_path = resolve_xml_path(sys.argv[1] if len(sys.argv) == 2 else None)

if len(sys.argv) == 1:
    print(f"未提供 XML 路径，默认使用：{DEFAULT_GO2W_XML}")

if not xml_path.exists():
    print(f"错误：找不到 XML 文件：{xml_path}")
    sys.exit(1)


# ============================================================
# 3. 加载 MuJoCo 模型
# ============================================================

# model：机器人模型的静态信息
# 包括 body、joint、actuator、sensor 等结构
model = mujoco.MjModel.from_xml_path(str(xml_path))

# data：仿真运行时状态
# 包括 qpos、qvel、ctrl、sensordata 等
data = mujoco.MjData(model)


# ============================================================
# 4. 打印模型信息
# ============================================================

print("模型加载成功。")
print(f"XML 文件: {xml_path}")
print(f"执行器数量 model.nu = {model.nu}")
print("")


# ============================================================
# 5. 打印 actuator 列表
# ============================================================

print("==============================")
print("Actuator 通道列表")
print("==============================")

for actuator_id in range(model.nu):

    # 根据 actuator_id 获取 actuator 名称
    actuator_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_id
    )

    if actuator_name is None:
        actuator_name = "(unnamed)"

    # 读取控制范围
    ctrl_min = model.actuator_ctrlrange[actuator_id, 0]
    ctrl_max = model.actuator_ctrlrange[actuator_id, 1]

    print(
        f"ctrl[{actuator_id:2d}] -> {actuator_name:30s} "
        f"range = [{ctrl_min:8.3f}, {ctrl_max:8.3f}]"
    )


# ============================================================
# 6. 测试参数
# ============================================================

# 每个 actuator 测试多少秒
# 例如 4 秒表示：
# ctrl[0] 动 4 秒，然后 ctrl[1] 动 4 秒，然后 ctrl[2] 动 4 秒……
test_time_per_actuator = 4.0

# 正弦控制频率，单位 Hz
# 0.5 Hz 表示 2 秒一个周期
# 关节会比较慢地来回摆动
control_frequency = 0.5

# 控制幅度比例
# 0.05 表示使用最大控制范围的 5%
# 如果动作太小看不清，可以改成 0.10
# 如果动作太剧烈，可以改成 0.02
control_scale = 0.06

# 每个仿真步之后暂停多久，单位秒
# 数值越大，画面越慢
sleep_time = 0.002

# 是否在测试不同 actuator 之间暂停一下
# 方便你看清终端当前切换到哪个 ctrl[i]
pause_between_actuators = 1.0


# ============================================================
# 7. 程序开始时只 reset 一次
# ============================================================

# 这里只重置一次。
# 后面切换 actuator 时不再 reset。
mujoco.mj_resetData(model, data)

# 所有 actuator 控制量先清零
data.ctrl[:] = 0.0


# ============================================================
# 8. 打开 viewer
# ============================================================

with mujoco.viewer.launch_passive(model, data) as viewer:

    print("")
    print("viewer 已打开。")
    print("程序开始时已经 reset 一次。")
    print("后续测试 ctrl[0] 到 ctrl[n] 时不会再 reset。")
    print("机器人会保持连续仿真状态。")
    print("")

    # ------------------------------------------------------------
    # 外层循环：按顺序测试每一个 actuator
    # ------------------------------------------------------------
    for actuator_id in range(model.nu):

        # 如果用户关闭 viewer，就提前退出
        if not viewer.is_running():
            break

        # 获取 actuator 名称
        actuator_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_id
        )

        if actuator_name is None:
            actuator_name = "(unnamed)"

        # 获取控制范围
        ctrl_min = model.actuator_ctrlrange[actuator_id, 0]
        ctrl_max = model.actuator_ctrlrange[actuator_id, 1]

        # 计算安全测试幅度
        # 例如控制范围是 [-23.7, 23.7]
        # control_scale = 0.06
        # 那么实际测试幅度大约是 23.7 * 0.06
        max_abs_ctrl = min(abs(ctrl_min), abs(ctrl_max))
        test_amplitude = control_scale * max_abs_ctrl

        print("")
        print("========================================")
        print(f"现在测试 ctrl[{actuator_id}] -> {actuator_name}")
        print(f"控制范围: [{ctrl_min:.3f}, {ctrl_max:.3f}]")
        print(f"测试幅度: ±{test_amplitude:.3f}")
        print("注意：这次不会重置机器人状态。")
        print("请观察当前是哪一个关节/轮子在动。")
        print("========================================")

        # --------------------------------------------------------
        # 切换 actuator 前，先让所有 actuator 停止一小段时间
        # --------------------------------------------------------
        # 这一步不是 reset，只是把控制输入归零。
        # 机器人仍然保持当前姿态和速度状态。
        stop_start_time = time.time()

        while viewer.is_running() and time.time() - stop_start_time < pause_between_actuators:

            # 所有控制输入置零
            data.ctrl[:] = 0.0

            # 仿真继续推进，不重置
            mujoco.mj_step(model, data)

            # 更新画面
            viewer.sync()

            # 放慢显示
            time.sleep(sleep_time)

        # --------------------------------------------------------
        # 当前 actuator 的测试开始时间
        # --------------------------------------------------------
        start_time = time.time()

        # --------------------------------------------------------
        # 内层循环：只驱动当前 actuator
        # --------------------------------------------------------
        while viewer.is_running() and time.time() - start_time < test_time_per_actuator:

            # 当前 actuator 已经测试了多久
            t = time.time() - start_time

            # 生成正弦信号
            # sin_signal 的范围是 [-1, 1]
            sin_signal = np.sin(2.0 * np.pi * control_frequency * t)

            # 先清零所有 actuator
            # 这样可以保证只有当前 actuator 在被主动驱动
            data.ctrl[:] = 0.0

            # 只给当前 actuator 输入控制量
            data.ctrl[actuator_id] = test_amplitude * sin_signal

            # 推进一小步物理仿真
            mujoco.mj_step(model, data)

            # 同步 viewer 画面
            viewer.sync()

            # 放慢一点，方便观察
            time.sleep(sleep_time)


# ============================================================
# 9. 测试结束
# ============================================================

print("")
print("不重置的 actuator 顺序测试结束。")
