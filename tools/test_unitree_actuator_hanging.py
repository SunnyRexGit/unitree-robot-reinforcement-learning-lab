"""
test_unitree_actuator_hanging.py
作用：
1. 加载 Unitree MuJoCo XML 模型
2. 把机器人机身固定在空中
3. 关闭重力，避免腿和轮子因为重力自然下垂得太厉害
4. 依次测试每一个 actuator
5. 每次只驱动一个 actuator，其他 actuator 全部置零
6. 用于清楚观察 ctrl[i] 到底控制哪个关节/轮子
运行示例：
.venv/bin/python tools/test_unitree_actuator_hanging.py unitree_mujoco/unitree_robots/go2w/scene.xml
说明：
这个脚本不是控制器，也不是强化学习环境。
它只是为了检查执行器映射关系。
核心思想：
- Unitree 机器人通常有一个 freejoint，表示机身可以在空间中自由移动。
- freejoint 的 qpos 包含：
  x, y, z, qw, qx, qy, qz
- 我们每一步都强制把机身 freejoint 的位置和姿态改回固定值。
- 这样机身就像被“吊”在空中一样。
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
if len(sys.argv) > 2:
    print("用法错误：最多提供一个 XML 文件路径。")
    print("示例：.venv/bin/python tools/test_unitree_actuator_hanging.py unitree_mujoco/unitree_robots/go2w/scene.xml")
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
# model 保存机器人结构，例如 body、joint、actuator、sensor 等
model = mujoco.MjModel.from_xml_path(str(xml_path))
# data 保存仿真运行时状态，例如 qpos、qvel、ctrl 等
data = mujoco.MjData(model)
# ============================================================
# 4. 关闭重力
# ============================================================
# model.opt.gravity 是 MuJoCo 的重力向量
# 默认通常是 [0, 0, -9.81]
#
# 这里设成 [0, 0, 0]，让机器人不会因为重力往下掉。
# 这样更适合观察关节和轮子本身的运动。
model.opt.gravity[:] = [0.0, 0.0, 0.0]
# ============================================================
# 5. 找到机器人机身的 freejoint
# ============================================================
# MuJoCo 里的 joint 类型：
# 0 = free joint，自由关节，通常用于机器人 floating base
# 1 = ball joint
# 2 = slide joint
# 3 = hinge joint
#
# Unitree 这类移动机器人一般第一个 joint 就是 freejoint。
free_joint_id = None
for joint_id in range(model.njnt):
    joint_type = int(model.jnt_type[joint_id])
    if joint_type == 0:
        free_joint_id = joint_id
        break
if free_joint_id is None:
    print("错误：模型中没有找到 freejoint。")
    print("这个悬空固定脚本需要机器人有 floating base/freejoint。")
    sys.exit(1)
# ============================================================
# 6. 获取 freejoint 在 qpos 和 qvel 里的起始位置
# ============================================================
# 对 freejoint 来说：
# qpos 占 7 个数：
#   qpos[0:3] = x, y, z
#   qpos[3:7] = qw, qx, qy, qz
#
# qvel 占 6 个数：
#   qvel[0:3] = 平动速度
#   qvel[3:6] = 角速度
free_qpos_start = int(model.jnt_qposadr[free_joint_id])
free_qvel_start = int(model.jnt_dofadr[free_joint_id])
free_joint_name = mujoco.mj_id2name(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    free_joint_id
)
if free_joint_name is None:
    free_joint_name = "(unnamed freejoint)"
# ============================================================
# 7. 初始化模型状态
# ============================================================
# 重置一次仿真数据
mujoco.mj_resetData(model, data)
# 设置悬空高度
# 对 Go2/Go2W 来说，0.8 米通常比较方便观察。
# 如果你觉得太低，可以改成 1.0。
# 如果你觉得太高，可以改成 0.6。
hover_height = 0.8
# 读取当前 freejoint 的初始 qpos
fixed_base_qpos = data.qpos[free_qpos_start:free_qpos_start + 7].copy()
# 强制设置机身位置：
# x = 0
# y = 0
# z = hover_height
fixed_base_qpos[0] = 0.0
fixed_base_qpos[1] = 0.0
fixed_base_qpos[2] = hover_height
# 保持原始姿态四元数不变
# fixed_base_qpos[3:7] 是 qw, qx, qy, qz
# 如果原始姿态就是水平的，就不需要改。
# ============================================================
# 8. 定义一个函数：把机身锁定在空中
# ============================================================
def lock_base_in_air():
    """
    把机器人 floating base 固定在空中。
    每次调用时做两件事：
    1. 把 freejoint 的 qpos 改回固定位置和姿态
    2. 把 freejoint 的 qvel 清零，防止机身积累速度
    注意：
    这里只固定机身，不固定腿部和轮子关节。
    所以腿和轮子仍然可以被 actuator 驱动。
    """
    # 固定机身的位置和姿态
    data.qpos[free_qpos_start:free_qpos_start + 7] = fixed_base_qpos
    # 清零机身的平动速度和角速度
    data.qvel[free_qvel_start:free_qvel_start + 6] = 0.0
# 程序刚开始先锁一次
lock_base_in_air()
# 根据当前 qpos/qvel 重新计算 MuJoCo 内部状态
mujoco.mj_forward(model, data)
# ============================================================
# 9. 打印模型和 actuator 信息
# ============================================================
print("模型加载成功。")
print(f"XML 文件: {xml_path}")
print(f"freejoint: joint_id = {free_joint_id}, name = {free_joint_name}")
print(f"free_qpos_start = {free_qpos_start}")
print(f"free_qvel_start = {free_qvel_start}")
print(f"悬空高度 hover_height = {hover_height}")
print(f"执行器数量 model.nu = {model.nu}")
print("")
print("==============================")
print("Actuator 通道列表")
print("==============================")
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
        f"ctrl[{actuator_id:2d}] -> {actuator_name:30s} "
        f"range = [{ctrl_min:8.3f}, {ctrl_max:8.3f}]"
    )
# ============================================================
# 10. 设置 actuator 测试参数
# ============================================================
# 每个 actuator 测试多少秒
test_time_per_actuator = 4.0
# 两个 actuator 测试之间停顿多少秒
pause_between_actuators = 1.0
# 正弦控制频率，单位 Hz
# 0.5 Hz 表示 2 秒一个周期
control_frequency = 0.5
# 控制幅度比例
# 0.06 表示使用最大控制范围的 6%
# 如果动作太小，可以改成 0.10
# 如果动作太大，可以改成 0.03
control_scale = 0.06
# 每一步暂停时间，单位秒
# 用于让 viewer 不要跑得太快
sleep_time = 0.002
# ============================================================
# 11. 打开 MuJoCo viewer
# ============================================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    print("")
    print("viewer 已打开。")
    print("机器人机身会被固定在空中。")
    print("接下来会依次测试 ctrl[0] 到 ctrl[n]。")
    print("每次只驱动一个 actuator，其余 actuator 置零。")
    print("")
    # ------------------------------------------------------------
    # 外层循环：依次测试每一个 actuator
    # ------------------------------------------------------------
    for actuator_id in range(model.nu):
        # 如果 viewer 被用户关闭，就退出循环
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
        # 读取 actuator 的控制范围
        ctrl_min = model.actuator_ctrlrange[actuator_id, 0]
        ctrl_max = model.actuator_ctrlrange[actuator_id, 1]
        # 计算最大安全控制幅度
        max_abs_ctrl = min(abs(ctrl_min), abs(ctrl_max))
        # 实际测试幅度
        test_amplitude = control_scale * max_abs_ctrl
        print("")
        print("========================================")
        print(f"现在测试 ctrl[{actuator_id}] -> {actuator_name}")
        print(f"控制范围: [{ctrl_min:.3f}, {ctrl_max:.3f}]")
        print(f"测试幅度: ±{test_amplitude:.3f}")
        print("请观察哪个关节/轮子在运动。")
        print("========================================")
        # --------------------------------------------------------
        # 切换 actuator 前，先暂停一小段时间
        # --------------------------------------------------------
        pause_start_time = time.time()
        while viewer.is_running() and time.time() - pause_start_time < pause_between_actuators:
            # 所有 actuator 控制量清零
            data.ctrl[:] = 0.0
            # 锁定机身
            lock_base_in_air()
            # 推进仿真
            mujoco.mj_step(model, data)
            # 再锁一次机身，防止 mj_step 后机身状态被动力学改变
            lock_base_in_air()
            # 更新 viewer
            viewer.sync()
            # 放慢显示
            time.sleep(sleep_time)
        # --------------------------------------------------------
        # 当前 actuator 测试开始
        # --------------------------------------------------------
        start_time = time.time()
        while viewer.is_running() and time.time() - start_time < test_time_per_actuator:
            # 当前测试经过的时间
            t = time.time() - start_time
            # 生成正弦信号，范围 [-1, 1]
            sin_signal = np.sin(2.0 * np.pi * control_frequency * t)
            # 先清零所有 actuator
            data.ctrl[:] = 0.0
            # 只驱动当前 actuator
            data.ctrl[actuator_id] = test_amplitude * sin_signal
            # 在仿真前锁定机身
            lock_base_in_air()
            # 推进一步仿真
            mujoco.mj_step(model, data)
            # 在仿真后再次锁定机身
            lock_base_in_air()
            # 同步 viewer 显示
            viewer.sync()
            # 放慢显示
            time.sleep(sleep_time)
# ============================================================
# 12. 结束
# ============================================================
print("")
print("悬空 actuator 顺序测试结束。")
