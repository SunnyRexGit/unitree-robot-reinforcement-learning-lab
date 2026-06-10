# MuJoCo Unitree Reinforcement Learning

这是一个面向 Unitree 机器人强化学习仿真的实验项目，当前主线目标是基于 MuJoCo、Gymnasium 和 Stable-Baselines3，为 Unitree Go2W 轮腿机器人搭建可训练、可调试、可逐步演进的强化学习环境。

项目目前重点不是直接训练出完整步态，而是先把底层仿真链路、执行器映射、站立姿态控制和轮子前进控制拆开验证。这样做可以避免一开始就让 PPO 直接输出大力矩，导致机器人抽搐、摔倒，并且难以判断问题来自模型、控制器还是奖励函数。

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── path
├── envs/
│   └── go2w_pd_env.py
├── tests/
│   ├── test_go2w_env_random.py
│   ├── test_go2w_hold_pose.py
│   └── test_go2w_wheel_forward.py
├── training/
│   └── train_go2w_ppo_pd.py
├── play/
│   └── play_go2w_ppo_pd.py
├── tools/
│   ├── inspect_unitree_model.py
│   ├── load_unitree_xml.py
│   ├── smoke_test_mujoco.py
│   ├── test_unitree_actuator_all.py
│   ├── test_unitree_actuator_hanging.py
│   └── test_unitree_actuator_sequence.py
├── models/
└── unitree_mujoco/
```

目录说明：

- `envs/`：Gymnasium 强化学习环境。当前核心环境是 `UnitreeGo2WEnvPD`，使用 PD 控制器把策略动作转换为关节控制量。
- `tests/`：面向机器人控制流程的实验脚本，包括随机动作环境测试、站姿保持测试和轮子前进测试。
- `training/`：强化学习训练入口，目前使用 Stable-Baselines3 的 PPO。
- `play/`：加载已训练模型并在 MuJoCo viewer 中播放。
- `tools/`：模型加载、结构检查、actuator 通道检查等诊断工具。
- `models/`：训练得到的模型文件输出目录，默认不提交 `.zip` 训练产物。
- `unitree_mujoco/`：Unitree 官方 MuJoCo 机器人模型、资源和示例代码。
- `path`：`unitree_mujoco/unitree_robots/` 下机器人 XML 路径清单，方便快速查找模型。

各代码目录内也有简短 README，可直接查看对应目录的运行方式和用途。

## 环境安装

建议使用 Python 虚拟环境：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

如果已经存在 `.venv`，可以直接使用：

```bash
.venv/bin/python --version
```

建议从项目根目录运行脚本。项目脚本内部会尽量基于脚本所在位置解析路径，因此在 IDE 中直接运行也可以避免大多数相对路径问题。

本项目当前验证过的主要版本：

```text
Python 3.12.3
MuJoCo 3.9.0
Gymnasium 1.2.2
Stable-Baselines3 2.8.0
```

## 运行方法

### 1. 检查 MuJoCo 是否可用

```bash
.venv/bin/python tools/smoke_test_mujoco.py
```

### 2. 检查 Go2W 模型结构

```bash
.venv/bin/python tools/inspect_unitree_model.py unitree_mujoco/unitree_robots/go2w/scene.xml
```

Go2W 当前模型的关键信息：

```text
nq = 23
nv = 22
nu = 16
actuator = 12 个腿部电机 + 4 个轮子电机
```

### 3. 测试站立姿态保持

```bash
.venv/bin/python tests/test_go2w_hold_pose.py
```

这个脚本会用简单 PD 控制器保持腿部姿态，用来验证机器人能否在 MuJoCo 中相对稳定地站住。

### 4. 测试轮子前进

```bash
.venv/bin/python tests/test_go2w_wheel_forward.py
```

这个脚本让腿部继续用 PD 保持站立，同时给轮子 actuator 固定控制输入，用来确认轮子方向、轮子控制范围和前进趋势。

### 5. 测试 Gymnasium 环境

```bash
.venv/bin/python tests/test_go2w_env_random.py
```

该脚本会创建 `UnitreeGo2WEnvPD`，打开 viewer，并执行随机动作。随机动作不会让机器人学会走路，它只用于检查环境 reset、step、reward、终止条件和渲染是否正常。

### 6. 训练 PPO

```bash
.venv/bin/python training/train_go2w_ppo_pd.py
```

训练输出会保存到：

```text
models/ppo_go2w_pd.zip
```

当前训练脚本是小规模链路验证，不代表最终训练参数。

### 7. 播放训练结果

```bash
.venv/bin/python play/play_go2w_ppo_pd.py
```

播放前需要先完成一次训练，确保 `models/ppo_go2w_pd.zip` 存在。

## 开发流程

当前推荐开发顺序如下：

1. 模型加载：先用 `tools/load_unitree_xml.py` 和 `tools/inspect_unitree_model.py` 确认 XML、body、joint、actuator 和 sensor 都能正常加载。
2. 执行器映射：使用 `tools/test_unitree_actuator_*.py` 检查每个 `ctrl[i]` 对应哪个关节或轮子。
3. 姿态保持：用 `tests/test_go2w_hold_pose.py` 验证基础 PD 控制能否让机器人站稳。
4. 轮子前进：用 `tests/test_go2w_wheel_forward.py` 在站稳基础上单独测试轮子控制方向和强度。
5. 强化学习环境：把已验证的底层控制逻辑迁移到 `envs/go2w_pd_env.py`。
6. PPO 链路验证：先训练少量步数，确认 Gymnasium 和 Stable-Baselines3 的训练、保存、加载流程正确。
7. 奖励函数和控制结构迭代：逐步改进动作空间、轮子速度控制、奖励函数和终止条件。

## 基本算法原理

最初的直接控制形式是：

```text
PPO action -> data.ctrl
```

这种方式让随机初始化的神经网络直接输出 actuator 控制量，容易产生剧烈力矩，导致机器人抖动或摔倒。

当前项目采用更稳的分层控制形式：

```text
PPO action
    -> 目标关节角增量
    -> PD 控制器
    -> data.ctrl
    -> MuJoCo 仿真
```

PD 控制器公式为：

```text
ctrl = kp * (target_qpos - current_qpos) - kd * current_qvel
```

其中：

- `kp` 控制回到目标角度的力度。
- `kd` 提供阻尼，减少抖动。
- PPO 不再直接决定力矩，而是在默认站姿附近输出小幅动作修正。

奖励函数当前主要由以下部分构成：

- 前进速度奖励：鼓励机器人沿 x 方向移动。
- 直立奖励：鼓励机身保持朝上。
- 存活奖励：鼓励机器人保持未摔倒状态。
- 动作惩罚：限制过大的策略输出。

## 接下来的开发方向

后续可以沿着以下方向继续推进：

1. 将轮子从“固定力矩测试”升级为速度控制，并接入强化学习动作空间。
2. 将动作空间拆成腿部姿态修正和轮子速度命令，形成更清晰的轮腿分层控制。
3. 改进 observation，加入 IMU、关节速度、轮速、机身线速度和目标速度命令。
4. 改进 reward，加入速度跟踪、姿态稳定、能耗、侧向漂移和动作平滑惩罚。
5. 增加 curriculum learning，从站立、慢速前进、转向到复杂地形逐步训练。
6. 引入并行环境和更长训练步数，提高 PPO 采样效率。
7. 整理 sim-to-real 接口，使控制结构更接近 Unitree 低层控制接口。

## 备注

`unitree_mujoco/` 中包含 Unitree 官方模型和示例资源，文件较多是正常现象。根目录下的项目代码已经按环境、测试、训练、播放和工具进行了整理，后续开发建议继续保持这个结构。
