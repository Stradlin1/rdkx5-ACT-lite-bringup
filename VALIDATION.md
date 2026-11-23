# 2026-11-23 开发验证记录

本次执行：

```bash
cd rdk-x5-act-starter
PYTHONPATH=src pytest -q
python -m compileall -q src tools tests
```

结果：**21 passed**。覆盖：20Hz 对齐、ZOH、图像时间偏移与重复帧、odom/zeros 状态、动作提前对齐显式配置、时间倒退拒绝、BGR JPEG/RAW 解码、letterbox 形状、训练归一化与反归一化、ACT temporal ensemble、死开关/急停/帧龄/限幅、模拟双遍 AnyReader、LeRobot v2.1 接口替身写入、缺帧造成的时间段切分。

已知验证范围：

- **未实测：** 真实 ROS 2 bag 与版卡录包工具、LeRobot v2.1 软件版本适配、libx264/AV1、GPU 训练、ACT 双段权重拆分、ONNX 导出、OpenExplorer 编译、BPU runtime、X5 CPU 时间。
- **未包含：** 任何能向 `/cmd_vel` 或 STM32 发送命令的 ROS 2 节点。必须待 Gate G0–G5 通过后再编写、上板。
- **不可从本次测试推出：** 20Hz 上板能力、真实道路上的避障/路标识别、量化精度、实车安全性。

实现验收优先顺序：数据/时间/相机 > LeRobot 环境锁定 > CPU head Bench > BPU Vision 编译 > 不接电机实测 > 安全闭环。

## v0.1.1 帧率可配置修订

- 用逐 tick 整数纳秒舍入支持 20/24/25/30Hz，避免 30Hz 时 1e9 整除限制和定长截断误差。
- LeRobot 数据集的 FPS 从 staging 自动推断；不同 FPS 轨迹不得混入同一数据集。安全限幅改为使用 `SafetyConfig.control_hz`。
- 增加 30Hz 与跨频率回归测试。此前 **21 passed** 属于旧版本记录，本次提交需重新运行 `python -m pytest -q`；不宣称已实测 RDK X5 30Hz 闭环。
