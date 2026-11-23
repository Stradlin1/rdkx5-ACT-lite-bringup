# v1.0 架构审查 -> v1.1 修订建议

**结论：概念上可行；性能未实测；建议先通数据，再验证轻量 CPU 头及单路 BPU encoder。**

## 必须修改的设计决策

| 原稿 | 风险/问题 | v1.1 修正 |
| --- | --- | --- |
| `chunk_size=12, n_action_steps=12` + Temporal Ensembling | LeRobot ACT 在启用 temporal ensemble 时要求 `n_action_steps=1`；否则每 12 步才重算导致开环执行 | 使用 `chunk_size=12, n_action_steps=1, coeff=0.01`，每个策略 tick 重算动作块 |
| RDK X5 端视觉 3–5ms、CPU 头 8–15ms、整链 15–30ms | 未见针对这份模型和 X5 的实测；ORT 不等于 PyTorch、数字不含图像采集队列 | 全部视为假设；先测 A55 头 p50/p95/p99，再测 BPU 视觉及传输；按 camera-ready -> publish + camera-age 两组时间测 |
| “模型缩减至原版 1/10” | ResNet18 视觉骨干未缩小，缩减的是 Transformer 部分，不能推断总参数/总耗时缩到 1/10 | 只说 Transformer 缩减；实际统计全模型和分段的参数、MACs、峰值内存 |
| `img_feat=[1,128,7,7]` 即可拼接 CPU 头 | LeRobot ACT CPU 头还需要 latent token、state token、二维位置编码、encoder/decoder，输出需按训练归一化反变换 | 采用官方模块 wrapper 方式拆分，逐层做 PyTorch/ORT 数值对比 |
| 任意 NV12/RGB 输入 BPU | 官方工具示例是标准化 NCHW float32 + `featuremap` + `no_preprocess`；NV12 是另一套输入类型/前处理链 | 先按官方实际 ONNX/YAML 对齐 input tensor；不得双重归一化 |
| `state` 不存在置零即可 | 如果训练真实 odom、部署置零，会造成严重分布偏移；官方示例的 Transformer wrapper 依赖 state | 首轮全程 zeros，或有实测 odom 则始终采用 odom；两种模式不能混用 |
| 纯视觉且额外雷达/超声安全 | 不是“严格无其他传感器”的系统，但可以是“纯视觉策略 + 独立安全层” | 术语统一，并规定安全传感器不参与主策略预测 |
| 仅通过离线动作曲线判断泛化 | 历史数据高度相关，离线 MAE 不能证明闭环长期安全 | episode/场地/照明隔离验证 + 车端闭环人工接管率/连续完成率 |
| 4GB OOM 用 Swap | Swap 会降低稳定性且产生长尾延迟，无法保障实时目标频率 | 降低 ROS 缓冲与节点数量，减少内存拷贝，必要时缩 CNN 模型，不依赖 Swap 达到实时性 |
| 遇复杂避障改 Diffusion Policy | DDIM 多轮迭代更可能恶化边缘 CPU 延迟；单幅图像也无法判断未观察到的任务目标 | 优先加入任务/路口意图标签或 deterministic lightweight CNN-BC/GRU；Diffusion 只作为后续离线研究 |

## 实际可实施的并行技术路线

### A. BC 基线（训练便宜、先做安全验证）

`RGB(224) -> ResNet18/Tiny CNN -> GAP -> MLP -> [vx,wz]`。在 PC 验证自动回中、离线误差、开环延迟。若 X5 ACT 头运行 p95 达不到目标，这条线保底获得直接视觉到运动的实时端侧模型。

### B. ACT 主线（双段异构）

`RGB -> normalized NCHW -> BPU ResNet18+proj -> [1,128,7,7] -> ORT CPU ACT head -> [1,12,2] -> inverse action normalization -> ACTTemporalEnsembler -> SafetyGate -> /cmd_vel`。

注意原版 LeRobot ACT 模型在推理时只在非训练分支使用零 latent，**VAE 的训练编码器不需要转到车端**，但必须保留主策略前向运算的所有依赖参数，不能只取一个普通 `nn.TransformerEncoder` 代替已训练头。

## 可配置频率下的时延与观测延迟

- 相机按原生帧率（预期 30 FPS）录包，先保存完整数据；dataset FPS 与在线控制频率单独配置。
- 20Hz 控制周期为 50ms、30Hz 为 33.33ms。`model inference <35ms` 仅可能是 20Hz 子预算，对 30Hz 已超周期，且不代表 `camera -> wheel <35ms`。
- 必须单独记录：采集帧到达间隔、采集时间与推理起始时间差、视频解码/缩放、BPU 调用、DMA/缓存拷贝、CPU ORT、动作集成/反归一化、安全门、ROS 发布和底盘响应。
- 建议性能准入门槛（工程建议，非现有测量）：运行 1000+ 帧后，**ready-to-command p95 < 控制周期 90%，p99 < 控制周期**（20Hz 约 45/50ms，30Hz 约 30/33.33ms）；图像年龄稳定、没有持续积压。否则优化推理、队列和缓存，或选择更低的策略频率/CNN-BC。
- 不能将 CPU `4线程`视为一定最优；A55 L2/LPDDR 开销可能使 2 线程更快，必须比较 p95/p99 和 CPU 温度频率。

## 时序和标签语义

- `/cmd_vel` 是遥控指令，不等于实际车速；STM32 控制是否线性、是否有加减速限制需要单独标定。
- 拍摄帧与操作员指令之间有反应/传输延迟，先实测再决定是否使用正向 action lead；默认 0 便于审计。
- 每次动作区间内加入纠偏样本，避免只采录完美巡线；弯道、光照、障碍物和路标分场景建立采集清单。
- 同一视觉路口如果允许左右两种合理决策，但输入没有路径任务标签，模型无法从图像唯一恢复人的选择。必须统一演示决策，或者额外提供 route intent 输入，避免“多模态犹豫”被误判为模型过小。

## 部署前不可越过的验收门槛

| Gate | 条件 | 当前状态 |
| --- | --- | --- |
| G0 话题检查 | 原生 30FPS RGB 相机 + 可配置策略频率 + Twist 遥控 + MCU watchdog + 急停 + 摄像头新鲜度可见 | 需要实车 |
| G1 数据小样 | 3–5 episode，双遍采样，色彩/左右/shape/单位/时间偏差报告合格 | 工具已写，需实测 |
| G2 训练数据 | v2.1 成功加载、按 episode 分组、归一化统计正常 | 适配器已写，需锁定 LeRobot |
| G3 ACT CPU 头 | 与 PyTorch CPU 输出对齐，X5 p95/p99 达标 | 待训练与上板 |
| G4 BPU Vision | Bayes-e `.bin` 编译，feature parity/量化误差合格 | 待训练与编译 |
| G5 静态 ROS 推理 | 持续运行 1000+ 帧，内存/温度/帧龄/超时受控，不接电机 | 待开发 |
| G6 动态测试 | 硬件急停与 watchdog 检验通过，架空轮、低速场地、干预率统计 | 禁止跳过前面 Gate |

## 重要参考

- D-Robotics `rdk_LeRobot_tools` 的 `stable` 分支：<https://github.com/D-Robotics/rdk_LeRobot_tools/tree/stable>
- LeRobot ACT 源码与配置：<https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/act>
- RDK X5 OpenExplorer 工具链：<https://developer.d-robotics.cc/rdk_x_doc/en/Advanced_development/toolchain_development/intermediate/environment_config>
- LeRobot Dataset v2.1 -> v3 说明：<https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx>
