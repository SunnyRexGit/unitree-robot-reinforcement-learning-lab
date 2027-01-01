# Unitree Go2 四足机器人强化学习

用 Gymnasium 和 Stable-Baselines3 的 PPO 在 MuJoCo 中训练 Go2，再迁移到 Gazebo Harmonic，借助 ROS 2 Jazzy 收发状态和关节目标。仓库包含 Go2 模型、地形、训练代码和已验证的权重，只面向仿真，无需宇树 SDK 或真机。

![Gazebo 原生回放中的十个时刻](docs/gazebo.png)

**连续路线**从 2 m 平地起步，经过 2.8 m 渐变斜坡（0° 至 20°）、1.2 m 过渡平台和 24 级楼梯（高 10 cm、深 30 cm），在顶端站稳 1 秒。Gazebo 实测用时 64.72 秒。

## 1. 准备环境

测试环境为 Ubuntu 24.04 x86-64、Python 3.12、CPU 版 PyTorch。以下命令在仓库根目录执行。仅运行 MuJoCo 时可以跳过 ROS 2 和 Gazebo。

```bash
git clone https://github.com/SunnyRexGit/unitree-robot-reinforcement-learning-lab.git
cd unitree-robot-reinforcement-learning-lab
sudo apt install python3-venv libgl1 libegl1 libglfw3
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl-cpu.lock.txt
```

## 2. 复现 MuJoCo 单项任务

```bash
./mujoco.sh flat --gui
./mujoco.sh slope --gui
./mujoco.sh stairs --gui
```

去掉 `--gui` 可无窗口评估。固定初始状态下，本机得到以下结果。

| 任务 | 权重 | 回放结果 |
| --- | --- | --- |
| 平地对角小跑 | Exp001，100 万步 | 12 秒平均速度 0.297 m/s |
| 渐变斜坡 | Exp004，200 万步 | 13.94 秒登顶 |
| 24 级楼梯 | Exp008，100 万步 | 45.86 秒登顶 |

`./mujoco.sh route` 用于查看迁移前的 Exp009 对照。该权重爬完 24 级后越界，预期输出 `outside_lane` 并返回失败状态。完整通关请运行下一节。

## 3. 复现 Gazebo 完整路线

在已安装 **ROS 2 Jazzy 和 Gazebo Harmonic** 的系统上，用新 Bash 终端编译。脚本使用系统 Python 生成 ROS 消息，使用项目的 `.venv` 执行策略。两者应为 Python 3.12。

```bash
sudo apt install build-essential cmake python3-colcon-common-extensions \
  ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-rmw-cyclonedds-cpp \
  ros-jazzy-gz-sim-vendor ros-jazzy-gz-plugin-vendor
./gazebo_ws/build.sh
./gazebo_ws/tuning/verify.sh          # 无窗口验收
./gazebo_ws/tuning/verify.sh --gui    # Gazebo 跟随视角
```

验收输出应包含 `success 24/24` 和 `hold=50`。详见 [参考结果](weights/gz/result.json)。每次复验在 `runs/verify_*` 下生成轨迹和结果。请串行运行，避免相同 ROS 域中的仿真互相干扰。

**复现条件**：Exp011 使用第 92,000 步的策略和随机种子 43，从 PPO 动作分布采样。四脚登顶并越过边缘后，用 0.2 秒逐步收步，由关节 PD 保持站姿。固定种子通过不代表任意种子都能通过，确定性动作评估最高完成 23 级。物理引擎版本、浮点计算和接触状态可能影响回放。

## 4. 训练与文件

```bash
./mujoco.sh train --terrain flat --smoke   # 2,304 步，含视频导出
./gazebo_ws/train.sh --smoke              # 1,000 步，检查 ROS 2 步进和 PPO 更新
```

MuJoCo 正式训练去掉 `--smoke`，地形可选 `flat`、`slope`、`stairs`、`mixed`、`route`。平地从头训练，其余任务从配置指定的随附权重开始。如需串联自己的新权重，请修改对应的 `initial_checkpoint`。训练导出视频需要可用的 EGL 渲染环境。

Gazebo 的第一轮微调用 `./gazebo_ws/train.sh`。要从随附的 Exp010 权重重跑第二轮 10 万步，执行 `./gazebo_ws/tuning/run.sh round 11 tuning/011.json`。输出写入 `runs/`，同名训练目录已存在时请先改名保留。重新训练的结果会有波动。

| 目录 | 内容 |
| --- | --- |
| `assets/robots/go2/` | Go2 关节模型、共享网格和 MuJoCo 场景 XML |
| `src/go2_rl/`、`configs/` | 环境、奖励、步态、课程训练和 PPO 参数 |
| `gazebo_ws/src/go2_route_gz/` | 连续场景 `worlds/route.sdf`、C++ 插件、ROS 2 消息与控制 |
| `weights/` | 各阶段 PPO 和配套归一化统计，`gz/` 包含通关策略与采样参数 |

Go2 模型及网格来自 [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco)，保留[原始 BSD 许可](licenses/unitree_mujoco.BSD-3-Clause.txt)。只加载可信来源的模型和归一化文件。
