# RDK X5 纯视觉模仿学习 / 瘦身 ACT — 工程启动包 v0.1.1

> **状态：数据侧与安全逻辑 MVP，尚未完成模型训练、BPU 编译或车端 ROS 2 控制。**
>
> 本包提供经过单元测试的离线工具和可复用的纯函数，但**不会**发送 `/cmd_vel`，因此不能被误认为可直接上车的自动驾驶系统。

## 1. 为什么从这里开始

目标是在 RDK X5（Bayes-e）上运行单目 RGB ACT 模仿学习策略。一个实际可操作的先后次序是：

1. **盘点车端：** 确认摄像头、底盘遥控、急停、录包和话题类型正常。
2. **先录 3–5 条试验轨迹：** 确认图像/控制时间对齐、RGB 方向、控制量范围。
3. **导出 LeRobot 数据集格式 v2.1：** 这里的 `v2.1` 指**数据格式**，不代表 `lerobot` 软件的 `v2.1` 发行版。
4. **训练最小 ACT 与 CNN-BC 基线：** 使用分轨迹的验证/测试集，记录训练和实车干预指标。
5. **先导出并压测推理头 CPU ONNX：** 确认 A55 能否稳定低于时延预算；然后再编译 BPU 视觉骨干。
6. **硬件安全复核后做架空轮子、低速、纠偏采集：** 必须有外部急停和 MCU 指令超时保护。

### 可配置 FPS：采集、训练、推理、控制相互独立

| 环节 | MVP 基线 | 关键约束 |
| --- | --- | --- |
| 相机和 ROS 2 原始 bag | 原生约 30 FPS | 不主动抽帧 |
| staging / LeRobot | 默认 30Hz，可用 `--fps 20/25/30` | 同一训练数据集统一 FPS |
| ACT 推理 | 初期目标 20Hz，可提升 30Hz | X5 必须实测时延 |
| `/cmd_vel` 控制 | 初期目标 20Hz，可配置 | 动作序列时间必须与训练一致或显式转换 |

`chunk_size=12` 在 30Hz 数据集对应 **0.4s**，在 20Hz 对应 **0.6s**。不能把 30Hz 训练得到的动作逐步按 20Hz 播放，否则改变了轨迹时间尺度。

30Hz 用整数纳秒的**有理时间网格**（33,333,333 / 33,333,334 ns），不会因为 30 不能整除 1e9 而报错或逐帧积累截断误差。详见 `docs/FPS_CONFIGURATION.md`。`configs/act_mvp.yaml` 是设计参考，目前 CLI 不会自动读取它，请用 `x5act-bag --fps 30` 指定目标数据频率。

## M1.1：已锁定上游源码版本

M1.1 将 D-Robotics/lerobot 和 rdk_LeRobot_tools 固定到完整 Git commit，并新增源代码结构检查器。执行方法及 GPU 兼容性风险详见 [docs/M1_1_UPSTREAM_LOCK.md](docs/M1_1_UPSTREAM_LOCK.md)。**仅完成上游源代码契约，尚未在 RTX 5060 CUDA 上安装和实测；当前 fork 的 `torch<2.7` 约束与 RTX 5060 的 Blackwell 支持存在冲突，需在 M1.2 解决。**

```bash
python tools/check_m1_upstream.py
# 安装并通过 CPU 依赖检查后:
python tools/check_m1_upstream.py --smoke
```

## 2. 文件结构

```text
configs/act_mvp.yaml            规格化配置基线（不是已验证的原生 LeRobot 配置）
src/x5_act/align.py             可配置 FPS 图像最近邻 /cmd_vel ZOH / 可选 odom 对齐
src/x5_act/rosbag_to_staging.py 双遍读取 ROS 2 bag，导出 PNG + samples.csv
src/x5_act/to_lerobot.py        v2.1 数据集适配器（强制检查版本）
src/x5_act/preprocess.py        RGB/等比例黑边补齐及参考 NCHW 归一化
src/x5_act/normalization.py     ACT 输出反归一化（恢复物理速度单位）
src/x5_act/runtime.py           12 步动作时序集成与失效保护限幅
src/x5_act/ort_bench.py         在实际 X5 上压测已有 transformer_head.onnx
tools/probe_board.sh            只读车端环境探测
tools/record_demo.sh            一次轨迹一次录包
tools/train_act_example.sh      固定分支后才可使用的训练命令示例
configs/m1_upstream.lock.json    M1.1 两个上游仓库的完整 Git SHA 和网络契约
tools/check_m1_upstream.py      验证已克隆的两个上游仓库 / 可选 CPU smoke
docs/M1_1_UPSTREAM_LOCK.md      模型结构、固定版本、安装风险与下一步
docs/ARCHITECTURE_REVIEW.md     架构更正、性能验证门槛、风险
docs/BOARD_PREPARATION.md       车端采集流程和验收表
tests/                         可独立测试，无需 RDK 板卡
```

## 3. PC 环境安装与测试

建议 Python 3.10 或 3.11，**先在 PC 运行本工具**，不要在 X5 上安装全套训练依赖。Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pytest -q
```

Linux：

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
pytest -q
```

## 4. 板端检查与首批数据采集

将 `tools/probe_board.sh` 复制到 X5 并执行：

```bash
sh probe_board.sh
ros2 topic list
ros2 topic type /ros_image/jpeg
ros2 topic hz /ros_image/jpeg
ros2 topic type /cmd_vel
```

推荐先记录 **3–5 条，每条 20–60 秒**，覆盖直线、缓弯、急弯、纠偏（总量不作为训练充分性的保证）。原始 bag 按相机原生速率记录，**不会限制为 20 FPS**；后续再选择训练数据集 FPS。当前工具默认把每条 bag 视为**一个 episode**：

```bash
# 摄像头/遥控/安全系统运行后，录一条；Ctrl-C 结束该条
ros2 bag record -o /root/bags/act_demo_001 /ros_image/jpeg /cmd_vel
# 若 /odom 存在且可靠，可额外加入 /odom /joy /safety_stop 以辅助调试
```

**录制前务必验证：** 录到的 `/cmd_vel` 是可靠遥控指令而非错接的空值；控制方向、速度单位正确；即使 ROS 2 进程卡住 MCU 也会超时制动。建议同时记录遥控手柄指令、最终发往底盘的命令和实际里程计（若可用），但训练只选定一个明确语义的动作标签话题。

## 5. ROS 2 bag -> 可配置 FPS 中间数据

先把 bag 目录复制到 PC，例如 `<your_pc>/bags/act_demo_001`。Windows：

```powershell
scp -r root@<RDK_IP>:/root/bags/act_demo_001 .\bags\
```

在 PC 上运行（实际路径按个人环境替换）：

```bash
x5act-bag \
  --bag ./bags/act_demo_001 \
  --out ./staging/episode_001 \
  --image-topic /ros_image/jpeg \
  --cmd-topic /cmd_vel \
  --state-mode zeros \
  --fps 30
```

如果 `/odom` 具有有效真实速度，也可以采用 `--state-mode odom --odom-topic /odom`，但训练和部署必须同用该模式；不能训练用 odom、部署时置零。两种模式应分别训练模型。

输出：`frames/000000.png`、`samples.csv`、`summary.json`。图像 224×224 RGB，**按原宽高比 letterbox 补黑边**，避免强制拉伸改变车道几何。读取视频数据采用双遍流式提取，不将整条压缩图像流加载到内存。

**时间对齐规则：** 统一使用 bag 记录时间戳（不混用 ROS Header 与 bag 时间）；目标 FPS 栅格选择距采样点最近的相机帧（最大差 25ms），动作标签取最后一条不晚于采样时刻的 `/cmd_vel`（ZOH，最长容许 200ms），过旧直接丢弃。图像出现重复采样也会丢弃。`action_lead_ms` 默认 0，只有测量过人工操控和图像延迟后才能改变。**由于丢帧会使时间网格出现空档，后续 LeRobot 转换器按连续时间段拆分 episode；默认拒绝长度小于 12 帧的片段，不能将有空档的轨迹压缩拼接。**

请打开几张 `frames/*.png` 检查左右方向、红绿颜色、摄像头视场与训练图像尺寸；查看 `summary.json` 中丢帧数、图像 95 分位间隔、命令年龄。相机实际帧率低于目标 FPS 时，**不能**靠重复图片伪装为新的有效图像；应分析丢帧或降低 `--fps`。

## 6. 中间数据 -> LeRobot v2.1 数据集

安装一个**确认生成 v2.1 数据格式**的 LeRobot 代码版本（通常是 v0.3.x 系列或地瓜适配分支）。不要直接安装未经确认的最新 `lerobot` 主分支：它可能生成 v3 数据集。

```bash
x5act-lerobot \
  --staging ./staging \
  --out ./data/lerobot_x5_act \
  --repo-id local/rdk-x5-act \
  --task lane_following
```

转换器自动读取 staging 的 `summary.json` 中的 FPS，同一 LeRobot 数据集内必须统一 FPS，也可用 `--fps 30` 显式核验。转换器还会检查 `CODEBASE_VERSION == v2.1`，不满足就拒绝生成；不会靠伪造 `meta/info.json` 假装版本匹配。`dataset` 输出包含：

- `observation.images.front`：单目 RGB，`[3,224,224]` 的视觉特征定义。
- `observation.state`：`[vx,wz]`，由 `--state-mode` 决定，默认两维恒零占位（当前官方导出工具预期存在此字段）。
- `action`：`[vx,wz]`，**m/s 与 rad/s**。

无论有没有 odom，**状态占位不得误用此前发出的 `/cmd_vel` 作为真实速度**。转换后需检查 `meta/info.json` 的 `codebase_version`、`fps`、总帧数、相机/动作 shape，并实际加载一次数据集。

**视频编码：** 如果 v2.1 的导出栈依赖的 AV1 编码失败，可在锁定环境的相应 LeRobot 版本中配置 H.264/libx264；当前适配器保留底层默认视频编码，不做未经验证的强制 codec 切换。可先用 `--images-not-video` 测试数据结构，但该模式需确认后续训练兼容。

## 7. ACT 参数基线（修正版）

| 参数 | MVP 值 | 原因 |
| --- | ---: | --- |
| 图像 | 224×224 RGB | 视觉特征预计为 7×7（ResNet18 标准末级下采样） |
| `chunk_size` | 12 | 预测未来 12 个动作点（30Hz=0.4s；20Hz=0.6s） |
| `n_action_steps` | **1** | 时序集成必须每个控制 tick 重新推理 |
| `temporal_ensemble_coeff` | 0.01 | LeRobot ACT 时序集成的常用基线 |
| `dim_model` / `dim_feedforward` | 128 / 512 | 先压缩 Transformer 计算量 |
| encoder / decoder | 2 / 1 | 小型动作预测头 |
| `latent_dim` | 16 | VAE 训练；推理 latent 置零 |
| `state_dim` / `action_dim` | 2 / 2 | 注意是否真的有里程计 |

示例训练命令保存在 `tools/train_act_example.sh`，**未在本环境安装匹配 LeRobot 软件进行执行**。必须先锁定 D-Robotics/lerobot 的具体分支/commit 并核对 CLI 参数名；训练和验证集应该按独立 episode/路段/时间分组，而不能从高度相似视频帧中随机抽样分割。

## 8. 瘦身 ACT -> BPU + CPU 异构部署（后续里程碑）

参考 <https://github.com/D-Robotics/rdk_LeRobot_tools> 的 `stable` 分支，但**不能直接照搬 `bpu_control_robot.py`**：示例主要面向 S100、HBM runtime、两路相机；本项目是 X5、`.bin`、单目相机和 CPU ONNX 头。

| 阶段 | 验证要求 |
| --- | --- |
| PyTorch Full | `[1,3,224,224]` 和 `[1,2]` -> `[1,12,2]` 的严格输入输出一致性 |
| Vision ONNX | ResNet18 + input_proj，输出 `[1,128,7,7]`，opset11 |
| Head ONNX | 输入视觉 feature、归一化 state；输出 `[1,12,2]`（**归一化动作**）；建议先试 opset13 |
| ONNX Runtime CPU | `x5act-ort-bench --model transformer_head.onnx --threads 4`；实际跑 1/2/4 线程比较 p95/p99 |
| OpenExplorer X5 | `hb_mapper checker` -> `hb_mapper makertbin`，`march: bayes-e`，生成 `.bin` |
| 量化校验 | PyTorch vs Vision ONNX vs BPU 视觉 feature；真实动作误差与轨迹稳定性 |
| 闭环验收 | 实测图像年龄、预处理、BPU、传输、CPU、后处理、安全拦截、`/cmd_vel` 的整体 p95/p99 |

**必须显式反归一化：** 通过训练检查点产生的动作 `mean/std`（或其等价后处理）将预测归一化动作恢复成 m/s、rad/s 后再进行限幅。不能将 `[1,12,2]` 的裸 ONNX 张量直接发给底盘。

**必须匹配视觉归一化：** 官方导出示例通过 `policy.normalize_inputs` 生成校准数据，采用 `featuremap + NCHW + no_preprocess`。本包的 ImageNet 均值/方差只是参考示例；实际部署时应使用**训练所得确切图像归一化统计量**，也可重新设计 NV12 输入链，但需要重新校准并对齐精度。

## 9. 安全与验收

- 车端主策略只是**视觉决策**；独立超声、雷达和遥控开关仅可作为安全 veto，不把它们作为策略输入。
- 软件 SafetyGate 对画面超时、遥控使能过期、预测超时、碰撞触发或模型异常立即输出零速度；切记 ROS 层软件检查**无法代替** STM32 独立指令超时及硬件急停。
- 先空载架轮，再无人车低速受控场地，再尝试有限障碍物绕行。不要在公共道路或有人活动区域做尚未验证的学习策略测试。
- 见 `docs/ARCHITECTURE_REVIEW.md` 的逐门槛验收表，不接受仅凭验证集 MSE 认定闭环成功。

## 10. 当前验证边界

本仓库的 `pytest` 包含时间对齐、模拟双遍 ROS bag 导出、图像形状与 BGR 检测、LeRobot 适配器接口模拟、动作归一化、时序集成以及失效安全逻辑。**本次没有连接用户的 RDK X5，没有真实 bag、未安装可用 LeRobot v2.1 环境，也没有编译 `.bin` 或运行 ROS 2 电机控制。**

代码不需要访问云端或联网即可运行单元测试。所有实车动作的实施都需要上板实测结果和硬件安全检查。
