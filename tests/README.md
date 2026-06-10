# tests

这里存放开发流程中的验证脚本，不是自动化单元测试。

推荐从项目根目录运行：

```bash
.venv/bin/python tests/test_go2w_hold_pose.py
.venv/bin/python tests/test_go2w_wheel_forward.py
.venv/bin/python tests/test_go2w_env_random.py
```

脚本说明：

- `test_go2w_hold_pose.py`：测试腿部 PD 姿态保持。
- `test_go2w_wheel_forward.py`：腿部保持站立，轮子给固定控制输入，检查前进趋势。
- `test_go2w_env_random.py`：创建 Gymnasium 环境并执行随机动作，检查 reset/step/render 流程。
