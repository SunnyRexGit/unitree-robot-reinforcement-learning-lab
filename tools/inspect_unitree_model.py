"""
inspect_unitree_model.py
作用：
读取一个 Unitree MuJoCo XML 模型，并打印模型内部结构信息。
重点查看：
1. body 名称：机器人有哪些刚体
2. joint 名称：机器人有哪些关节
3. actuator 名称：哪些关节可以被控制
4. sensor 名称：模型里有哪些传感器
5. keyframe 名称：XML 是否自带初始姿态，例如 stand / home / default
运行示例：
.venv/bin/python tools/inspect_unitree_model.py unitree_mujoco/unitree_robots/go2w/scene.xml
注意：
这个脚本不打开可视化窗口，只打印结构信息。
"""
import sys
import mujoco

from path_utils import DEFAULT_GO2W_XML, resolve_xml_path

# ============================================================
# 1. 读取命令行参数
# ============================================================
if len(sys.argv) > 2:
    print("用法错误：最多提供一个 XML 文件路径。")
    print("示例：.venv/bin/python tools/inspect_unitree_model.py unitree_mujoco/unitree_robots/go2w/scene.xml")
    sys.exit(1)

# ============================================================
# 2. 检查 XML 路径是否存在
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
model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)
# ============================================================
# 4. 打印模型整体信息
# ============================================================
print("\n==============================")
print("模型基本信息")
print("==============================")
print(f"XML 路径: {xml_path}")
print(f"body 数量       model.nbody   = {model.nbody}")
print(f"joint 数量      model.njnt    = {model.njnt}")
print(f"自由度数量      model.nv      = {model.nv}")
print(f"位置变量数量    model.nq      = {model.nq}")
print(f"执行器数量      model.nu      = {model.nu}")
print(f"传感器数量      model.nsensor = {model.nsensor}")
print(f"keyframe 数量   model.nkey    = {model.nkey}")
# ============================================================
# 5. 打印 body 名称
# ============================================================
print("\n==============================")
print("Body 列表")
print("==============================")
for body_id in range(model.nbody):
    # mujoco.mj_id2name 可以通过 id 查询对象名称
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    # 有些对象可能没有名字，返回 None
    if body_name is None:
        body_name = "(unnamed)"
    print(f"body_id = {body_id:2d}, name = {body_name}")
# ============================================================
# 6. 打印 joint 名称和类型
# ============================================================
print("\n==============================")
print("Joint 列表")
print("==============================")
for joint_id in range(model.njnt):
    joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
    if joint_name is None:
        joint_name = "(unnamed)"
    # joint type 是整数编码
    # 0: free joint，自由关节，通常是机器人基座的 6 自由度
    # 1: ball joint，球关节
    # 2: slide joint，滑动关节
    # 3: hinge joint，转动关节
    joint_type = model.jnt_type[joint_id]
    # qpos 起始索引
    qpos_start = model.jnt_qposadr[joint_id]
    # qvel 起始索引
    qvel_start = model.jnt_dofadr[joint_id]
    print(
        f"joint_id = {joint_id:2d}, "
        f"name = {joint_name:30s}, "
        f"type = {joint_type}, "
        f"qpos_start = {qpos_start:2d}, "
        f"qvel_start = {qvel_start:2d}"
    )
# ============================================================
# 7. 打印 actuator 名称
# ============================================================
print("\n==============================")
print("Actuator 列表")
print("==============================")
for actuator_id in range(model.nu):
    actuator_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_id
    )
    if actuator_name is None:
        actuator_name = "(unnamed)"
    # ctrlrange 是控制输入范围
    # 例如 [-23.7, 23.7] 通常表示最大最小力矩或控制量
    ctrl_min = model.actuator_ctrlrange[actuator_id, 0]
    ctrl_max = model.actuator_ctrlrange[actuator_id, 1]
    print(
        f"actuator_id = {actuator_id:2d}, "
        f"name = {actuator_name:30s}, "
        f"ctrl_range = [{ctrl_min:8.3f}, {ctrl_max:8.3f}]"
    )
# ============================================================
# 8. 打印 sensor 名称
# ============================================================
print("\n==============================")
print("Sensor 列表")
print("==============================")
for sensor_id in range(model.nsensor):
    sensor_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_SENSOR,
        sensor_id
    )
    if sensor_name is None:
        sensor_name = "(unnamed)"
    # sensor_dim 表示这个传感器输出几个数
    sensor_dim = model.sensor_dim[sensor_id]
    # sensor_adr 表示这个传感器在 data.sensordata 里的起始位置
    sensor_adr = model.sensor_adr[sensor_id]
    print(
        f"sensor_id = {sensor_id:2d}, "
        f"name = {sensor_name:30s}, "
        f"dim = {sensor_dim}, "
        f"adr = {sensor_adr}"
    )
# ============================================================
# 9. 打印 keyframe 信息
# ============================================================
print("\n==============================")
print("Keyframe 列表")
print("==============================")
if model.nkey == 0:
    print("这个 XML 没有定义 keyframe。")
    print("所以 reset 时默认就是 XML 里的初始姿态。")
else:
    for key_id in range(model.nkey):
        key_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_KEY,
            key_id
        )
        if key_name is None:
            key_name = "(unnamed)"
        print(f"key_id = {key_id:2d}, name = {key_name}")
print("\n模型结构检查完成。")
