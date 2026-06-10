# training

这里存放强化学习训练入口。

运行：

```bash
.venv/bin/python training/train_go2w_ppo_pd.py
```

当前脚本会训练一个小规模 PPO 测试模型，并保存到：

```text
models/ppo_go2w_pd.zip
```

这个训练配置主要用于验证训练链路，不是最终步态训练参数。
