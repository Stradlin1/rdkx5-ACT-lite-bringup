# 采集、数据集、推理和控制的 FPS 配置

**原则：原始 30FPS 相机视频不因尚未验证的模型推理速度而提前抽帧。**

| 环节 | 推荐初值 | 注意事项 |
| --- | --- | --- |
| 原始 ROS 2 相机及 rosbag | 原生 30FPS（按实际测量） | `tools/record_demo.sh` 不限帧 |
| 数据集生成 | `x5act-bag --fps 30` | 20、24、25、30Hz 均可；同一数据集必须统一 |
| ACT 在线推理 | 先试 20Hz，再测 30Hz | 需实机确认完整时延 |
| 控制命令 | 先试 20Hz，再配置 30Hz | 与训练动作步长不同需显式时间重采样 |

```bash
sh tools/record_demo.sh demo_001
x5act-bag --bag ./bags/act_demo_001 --out ./staging/episode_001 --fps 30
x5act-lerobot --staging ./staging --out ./data/lerobot_x5_act --fps 30

# 保留原 bag，另建一套 20Hz 数据集，不覆盖 30Hz 数据：
x5act-bag --bag ./bags/act_demo_001 --out ./staging20/episode_001 --fps 20
```

**时序：** 30Hz 时间戳相邻间隔交替为 33,333,333 / 33,333,334ns。生成器使用逐 tick 的有理时间舍入，LeRobot 转换器按 tick 编号拆分丢帧后的片段。`chunk_size=12` 对应 30Hz 的 0.4s 或 20Hz 的 0.6s。

**配置说明：** `configs/act_mvp.yaml` 目前只是设计参考，并未被转换 CLI 自动加载；请显式使用 `--fps`。目前没有实车 ROS 2 推理/控制节点，`runtime.control_hz` 仍为规划目标。
