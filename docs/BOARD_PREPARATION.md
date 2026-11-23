# 第一轮上板准备 — 执行检查表

> 本文只做数据采集准备，不把学习策略直接连接电机。

## A. 连接及系统

1. 确认板卡是正确的一辆 RDK X5：如果两辆车热点使用同一 IP，请先确认连接的是哪辆车，避免把模型或设置复制错。
2. SSH：`ssh root@<RDK_IP>`；登录后执行 `free -h`、`uname -m`，记录 4GB/8GB、Ubuntu/ROS 版本。
3. 复制 `tools/probe_board.sh` 到车上执行 `sh probe_board.sh`，保存文本结果。
4. 确认 `/dev/video0` 与 `ros2 topic list`；若使用原有 USB 摄像头驱动，可参考：

```bash
ros2 launch hobot_usb_cam hobot_usb_cam_all.launch.py usb_video_device:=/dev/video0
```

这个命令仅适用于已安装相关 ROS 2 包、话题发布配置正确的车。优先使用已验证的前置相机参数，不随意改变位置、俯仰角和分辨率。

## B. 相机确认（尽量避免模型部署才发现问题）

```bash
ros2 topic type /ros_image/jpeg
ros2 topic hz /ros_image/jpeg
ros2 topic info /ros_image/jpeg
ros2 topic type /cmd_vel
ros2 topic info /cmd_vel
```

- `/ros_image/jpeg` 的消息应为 `sensor_msgs/msg/CompressedImage`；如果是其他消息，先查清类型。
- 用 `ros2 topic hz` 测量原生帧率（预期约 30FPS）。原始录包不降为 20FPS；若实际只有 10FPS，转换器不会通过重复旧图伪造 20/30FPS 新帧。
- 检查曝光/白平衡是否稳定、图像有无翻转。固定相机支架并做好位置标记。
- 验证 `/cmd_vel` 的 `linear.x` 是 m/s、`angular.z` 是 rad/s，确认相机、坐标系和底盘的左右转向符号一致。

## C. 遥控和安全系统

- **通道选择：** 最好分别记录手柄输入 `/joy`、遥控命令 `/teleop_cmd_vel`（如果存在）、安全裁剪后的 `/cmd_vel`，并记录最终哪个用于训练。实际记录前要以 `ros2 topic list` 为准。
- **死开关：** 手柄松开后不能持续运动；车端决策失联、摄像头丢帧、急停按钮触发应停机。
- **MCU watchdog：** STM32 必须独立于 ROS 2 在超时无新指令时停车；仅有 Python 的 SafetyGate 不足以构成安全机制。
- **场地：** 仅在隔离可控区域低速采集，移除行人和易损物件，预留独立遥控急停。

## D. 收集 3–5 条试验 episode

```bash
ros2 bag record -o /root/bags/act_demo_001 /ros_image/jpeg /cmd_vel
# Ctrl-C，检查 bag 结束保存成功，再开始下一条。
ros2 bag info /root/bags/act_demo_001
```

建议命名：`straight_001`、`curve_left_001`、`curve_right_001`、`recovery_left_001`、`recovery_right_001`。**只接受人工自愿纠偏**，不要故意在危险距离内制造险情。

把 3–5 条 bag 拷贝到 PC；每条跑 `x5act-bag --fps 30`（或选 20/25）；同一 LeRobot 数据集必须使用统一目标 FPS。`summary.json` 中主要检查：

1. `aligned_samples` 是否接近真实有效时长 × `summary.json` 的 `fps`（允许掉帧，但必须分析原因）。
2. 原生 30FPS 相机的 `source_image_gap_p95_ms` 通常接近 33.3ms；明显更大或多处时间空档时要检查丢帧。
3. `dropped` 的 `stale_command`、`image_skew` 和 `duplicate_image` 是否显著。
4. `frames/` 中相机方向、色彩和可通行路面是否合理。
5. `samples.csv` 中 `vx`、`wz` 是否具有实际变化；如果几乎全零，检查是否选错命令话题或录包处于刹车状态。

下一次协作需要的车端回传：`probe_board.sh` 文本、`ros2 bag info`、上述 3–5 个 episode 的 `summary.json`，或一小段经过脱敏的 bag。这样才能根据真实设备信息进入训练/编译阶段。
