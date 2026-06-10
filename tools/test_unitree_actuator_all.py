"""
test_unitree_actuator_all.py
作用：
1. 加载 Unitree MuJoCo XML 模型
2. 打开 viewer
3. 给每个 actuator 施加一个很小的正弦控制信号
4. 观察机器人哪些关节/轮子会动
5. 验证 data.ctrl 是否真的能控制模型
运行示例：
.venv/bin/python tools/test_unitree_actuator_all.py unitree_mujoco/unitree_robots/go2w/scene.xml
重要说明：
这个脚本不是控制器，也不是强化学习。
它只是“电机通道测试”。
如果机器人乱动、倒下，是正常现象。
"""
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

from path_utils import DEFAULT_GO2W_XML, resolve_xml_path

# ============================================================
# 1. 读取 XML 路径
# ============================================================
if len(sys.argv) > 2:
    print("用法错误：最多提供一个 XML 文件路径。")
    print("示例：.venv/bin/python tools/test_unitree_actuator_all.py unitree_mujoco/unitree_robots/go2w/scene.xml")
    sys.exit(1)
xml_path = resolve_xml_path(sys.argv[1] if len(sys.argv) == 2 else None)

if len(sys.argv) == 1:
    print(f"未提供 XML 路径，默认使用：{DEFAULT_GO2W_XML}")

if not xml_path.exists():
    print(f"错误：找不到 XML 文件：{xml_path}")
    sys.exit(1)
# ============================================================
# 2. 加载 MuJoCo 模型
# ============================================================
model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)
print("模型加载成功。")
print(f"执行器数量 model.nu = {model.nu}")
# ============================================================
# 3. 打印 actuator 对应关系
# ============================================================
print("\nActuator 通道如下：")
for actuator_id in range(model.nu):
    actuator_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_id
    )
    if actuator_name is None:
        actuator_name = "(unnamed)"
    ctrl_min = model.actuator_ctrlrange[actuator_id, 0]
    ctrl_max = model.actuator_ctrlrange[actuator_id, 1]
    print(
        f"ctrl[{actuator_id:2d}] -> {actuator_name:30s}, "
        f"range = [{ctrl_min:.3f}, {ctrl_max:.3f}]"
    )
# ============================================================
# 4. 设置测试参数
# ============================================================
# 测试总时长，单位秒
test_duration = 20.0
# 控制频率，单位 Hz
# 0.5 表示两秒一个周期
control_frequency = 0.5
# 控制幅度比例
# 这个数越大，动作越剧烈
# 建议从 0.05 或 0.1 开始
control_scale = 0.05
# ============================================================
# 5. 打开 viewer 并执行测试
# ============================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    print("\nviewer 已打开。")
    print("接下来会给所有 actuator 一个小幅正弦控制。")
    print("如果机器人轻微动起来，说明 actuator 通道是有效的。")
    start_time = time.time()
    while viewer.is_running() and time.time() - start_time < test_duration:
        # 当前时间
        t = time.time() - start_time
        # ------------------------------------------------------------
        # 5.1 生成一个正弦信号
        # ------------------------------------------------------------
        # sin_signal 的范围是 [-1, 1]
        sin_signal = np.sin(2.0 * np.pi * control_frequency * t)
        # ------------------------------------------------------------
        # 5.2 给每个 actuator 设置控制输入
        # ------------------------------------------------------------
        for actuator_id in range(model.nu):
            # 读取该 actuator 允许的控制范围
            ctrl_min = model.actuator_ctrlrange[actuator_id, 0]
            ctrl_max = model.actuator_ctrlrange[actuator_id, 1]
            # 计算最大可用幅度
            # 例如范围是 [-23.7, 23.7]，最大幅度就是 23.7
            max_abs_ctrl = min(abs(ctrl_min), abs(ctrl_max))
            # 给一个很小的控制量
            # control_scale = 0.05 意味着只用最大控制量的 5%
            ctrl_value = control_scale * max_abs_ctrl * sin_signal
            # 写入 MuJoCo 控制数组
            # data.ctrl 的长度等于 model.nu
            data.ctrl[actuator_id] = ctrl_value
        # ------------------------------------------------------------
        # 5.3 推进仿真
        # ------------------------------------------------------------
        mujoco.mj_step(model, data)
        # ------------------------------------------------------------
        # 5.4 同步 viewer
        # ------------------------------------------------------------
        viewer.sync()
        # ------------------------------------------------------------
        # 5.5 放慢一点，方便观察
        # ------------------------------------------------------------
        time.sleep(0.002)
# ============================================================
# 6. 结束测试
# ============================================================
print("Actuator 测试结束。")
