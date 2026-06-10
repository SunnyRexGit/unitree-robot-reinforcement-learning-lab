# play

这里存放模型播放和可视化脚本。

运行前先训练生成模型：

```bash
.venv/bin/python training/train_go2w_ppo_pd.py
```

然后播放：

```bash
.venv/bin/python play/play_go2w_ppo_pd.py
```

播放脚本会加载 `models/ppo_go2w_pd.zip` 并打开 MuJoCo viewer。
