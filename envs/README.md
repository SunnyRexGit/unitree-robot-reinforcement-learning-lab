# envs

这里存放 Gymnasium 强化学习环境。

当前核心文件：

- `go2w_pd_env.py`：Unitree Go2W 的 PD 控制版环境。策略动作表示目标关节角增量，再由 PD 控制器写入 MuJoCo `data.ctrl`。

一般不直接运行本目录文件，而是通过 `tests/`、`training/` 或 `play/` 调用。
