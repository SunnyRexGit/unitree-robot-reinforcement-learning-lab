# tools

这里存放 MuJoCo 和 Unitree 模型诊断工具。

推荐从项目根目录运行：

```bash
.venv/bin/python tools/inspect_unitree_model.py
.venv/bin/python tools/load_unitree_xml.py unitree_mujoco/unitree_robots/go2w/scene.xml
.venv/bin/python tools/test_unitree_actuator_hanging.py unitree_mujoco/unitree_robots/go2w/scene.xml
```

路径说明：

- XML 参数可以是绝对路径。
- XML 参数也可以是相对于项目根目录的路径，例如 `unitree_mujoco/unitree_robots/go2w/scene.xml`。
- 不传 XML 参数时，默认使用 Go2W 的 `scene.xml`。

工具说明：

- `inspect_unitree_model.py`：打印 body、joint、actuator、sensor、keyframe 等结构信息。
- `load_unitree_xml.py`：加载并显示指定 XML。
- `smoke_test_mujoco.py`：用一个简单方块模型检查 MuJoCo viewer。
- `test_unitree_actuator_all.py`：所有 actuator 同时给小幅正弦输入。
- `test_unitree_actuator_sequence.py`：按顺序逐个测试 actuator。
- `test_unitree_actuator_hanging.py`：悬空固定机身后逐个测试 actuator，便于观察映射。
- `path_utils.py`：工具脚本内部使用的路径解析辅助文件。
