"""
load_unitree_xml.py
作用：
1. 从命令行接收一个 MuJoCo XML 模型路径
2. 使用 mujoco.MjModel.from_xml_path() 加载机器人模型
3. 创建 mujoco.MjData，用于保存仿真运行时状态
4. 打开 MuJoCo viewer，可视化机器人
5. 慢速推进仿真，检查模型是否能正常显示
运行示例：
.venv/bin/python tools/load_unitree_xml.py unitree_mujoco/某个路径/robot.xml
注意：
这个脚本只负责“加载和显示模型”，不做强化学习训练。
这是进入 Unitree RL 前必须做的底层检查。
"""
import sys
import time
import mujoco
import mujoco.viewer

from path_utils import DEFAULT_GO2W_XML, resolve_xml_path

# ============================================================
# 1. 检查命令行参数
# ============================================================
# sys.argv 是命令行参数列表
# 例如运行：
# .venv/bin/python tools/load_unitree_xml.py robot.xml
#
# 那么：
# sys.argv[0] 是 "tools/load_unitree_xml.py"
# sys.argv[1] 是 "robot.xml"
if len(sys.argv) > 2:
    print("用法错误：最多提供一个 XML 模型路径。")
    print("示例：.venv/bin/python tools/load_unitree_xml.py unitree_mujoco/path/to/robot.xml")
    sys.exit(1)

# ============================================================
# 2. 获取 XML 文件路径
# ============================================================
xml_path = resolve_xml_path(sys.argv[1] if len(sys.argv) == 2 else None)

if len(sys.argv) == 1:
    print(f"未提供 XML 路径，默认使用：{DEFAULT_GO2W_XML}")

# 检查文件是否存在
if not xml_path.exists():
    print(f"错误：找不到 XML 文件：{xml_path}")
    print("请先用下面命令搜索 XML：")
    print('rg --files unitree_mujoco/unitree_robots | rg "\\.xml$"')
    sys.exit(1)
# 打印当前加载的模型路径，方便确认
print(f"正在加载 XML 模型：{xml_path}")
# ============================================================
# 3. 加载 MuJoCo 模型
# ============================================================
# MjModel 是 MuJoCo 的“模型结构”
# 它包含：
# - 机器人有多少 body
# - 有多少 joint
# - 有多少 actuator
# - 每个几何体、关节、电机的参数
#
# from_xml_path() 会读取 XML 文件，并解析成 MuJoCo 可运行的模型
model = mujoco.MjModel.from_xml_path(str(xml_path))
# ============================================================
# 4. 创建仿真数据对象
# ============================================================
# MjData 是 MuJoCo 的“运行时数据”
# 它包含：
# - 当前关节位置 qpos
# - 当前关节速度 qvel
# - 当前传感器数据 sensordata
# - 当前控制输入 ctrl
# - 当前接触力等
data = mujoco.MjData(model)
# ============================================================
# 5. 打印模型基本信息
# ============================================================
print("模型加载成功。")
print(f"body 数量      model.nbody = {model.nbody}")
print(f"joint 数量     model.njnt  = {model.njnt}")
print(f"自由度数量     model.nv    = {model.nv}")
print(f"位置变量数量   model.nq    = {model.nq}")
print(f"执行器数量     model.nu    = {model.nu}")
print(f"传感器数量     model.nsensor = {model.nsensor}")
# ============================================================
# 6. 打开 MuJoCo viewer
# ============================================================
# launch_passive() 会打开可视化窗口
# passive 的意思是：
# - viewer 只负责显示
# - 仿真推进由我们自己在 while 循环里调用 mj_step()
with mujoco.viewer.launch_passive(model, data) as viewer:
    print("viewer 已打开。")
    print("接下来会慢速运行 20 秒。")
    print("观察重点：机器人是否正常显示、是否穿地、是否飞走、是否疯狂抖动。")
    # 记录开始时间
    start_time = time.time()
    # 只运行 20 秒，避免无限循环
    while viewer.is_running() and time.time() - start_time < 20.0:
        # ------------------------------------------------------------
        # 推进一步物理仿真
        # ------------------------------------------------------------
        # 这里还没有控制器，也没有强化学习动作
        # 所以 data.ctrl 默认基本是 0
        mujoco.mj_step(model, data)
        # ------------------------------------------------------------
        # 同步 viewer 画面
        # ------------------------------------------------------------
        viewer.sync()
        # ------------------------------------------------------------
        # 放慢一点，方便观察
        # ------------------------------------------------------------
        time.sleep(0.002)
print("Unitree XML 加载测试结束。")
