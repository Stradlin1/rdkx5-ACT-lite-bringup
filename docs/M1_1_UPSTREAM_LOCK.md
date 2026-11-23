# M1.1 — 上游版本锁定与 ACT 模型结构（Source Lock）

状态：**源代码契约已核对；本机 PyTorch/CUDA、真实模型前向、ONNX、RDK X5 部署尚待实测**。这份文件是后续 M1.2–M1.5 的依赖基线，不能被当作已验证的 CUDA 环境。

## 1. 固定 Git Commit（不要 clone 后直接使用可移动的 main/stable）

所有完整 40 位 SHA 均记录在 [`configs/m1_upstream.lock.json`](../configs/m1_upstream.lock.json)。

| 组件 | Git 仓库 | 固定 Commit |
| --- | --- | --- |
| ACT 框架 + LeRobot v2.1 数据集 | https://github.com/D-Robotics/lerobot | `51e0e2507c3c0324b2e7e6c98b6098507a7cc4e5` |
| 地平线 ACT 双段导出参考 | https://github.com/D-Robotics/rdk_LeRobot_tools | `326ea043be204de25223d95c7d918efe8672dc66` (`stable` 提交) |

该 fork 通过 `python -m lerobot.scripts.train` 启动训练，**不是**新 LeRobot 的 `lerobot-train` 命令。本仓库的训练示例已同步更正，但 GPU 环境尚未验证。

该 fork 的 `lerobot/common/datasets/lerobot_dataset.py` 确认声明 `CODEBASE_VERSION = "v2.1"`；它的 `pyproject.toml` 中项目版本号是 `0.1.0`，**不是**数据集版本号。

Windows PowerShell（在本仓库根目录执行）：

```powershell
git clone https://github.com/D-Robotics/lerobot.git external/lerobot
git -C external/lerobot checkout --detach 51e0e2507c3c0324b2e7e6c98b6098507a7cc4e5
git clone https://github.com/D-Robotics/rdk_LeRobot_tools.git external/rdk_LeRobot_tools
git -C external/rdk_LeRobot_tools checkout --detach 326ea043be204de25223d95c7d918efe8672dc66
python tools/check_m1_upstream.py
```

脚本仅使用 Python 标准库，检查 SHA、未提交修改、ACT/Config 类结构、LeRobot 数据集版本和官方导出类存在性。故意不需要下载 PyTorch。源目录通过 `.gitignore` 排除。

安装可用 Python 依赖后，再执行 `python tools/check_m1_upstream.py --smoke`。此时才会实际构建模型并在 **CPU** 上运行一张全零输入；禁止将 smoke 结果解释为训练、量化精度或 X5 性能验证。

## 2. 确认的模块入口与结构

- 模型：`from lerobot.common.policies.act.modeling_act import ACTPolicy, ACT`
- 配置：`from lerobot.common.policies.act.configuration_act import ACTConfig`
- 特征类型：`from lerobot.configs.types import PolicyFeature, FeatureType`
- 单路相机：`observation.images.front`，形状 `(3,224,224)`
- 底盘状态：`observation.state`，形状 `(2,)`（首轮 zeros 模式）
- 输出：`action`，形状 `(2,)`，动作 Chunk 长度 `12`

必须显式配置 `input_features` 与 `output_features`，而不是依赖早期 LeRobot 的 `input_shapes/output_shapes` 参数。模型输入给 `ACT.forward` 时，图片通过 `batch["observation.images"] = [image]` 传入，状态为 `batch["observation.state"]`。`ACTPolicy.select_action` 负责归一化、动作反归一化和时序集成；`ACT.forward` 的裸预测是模型空间动作，不能直接当作 m/s、rad/s。

**训练和推理的 VAE 分支不同：** 训练可使用 `vae_encoder`、动作标签和 `action_is_pad`；`eval()` 且无训练 `action` 标签时 latent 为全零。M1.3 拆分时不可把 VAE 训练编码器当作车端推理依赖。

## 3. M1.3 拆分边界（M1.1 只定义契约）

```text
normalized RGB [1,3,224,224]
  -> ACT.backbone (IntermediateLayerGetter, resnet18.layer4)
  -> ACT.encoder_img_feat_input_proj (Conv2d 512->128, 1x1)
  -> Vision_Features [1,128,7,7]        [planned BPU]

normalized observation.state [1,2]
+ Vision_Features
  -> encoder_latent_input_proj (zero latent)
  -> encoder_robot_state_input_proj
  -> encoder_1d_feature_pos_embed
  -> encoder_cam_feat_pos_embed (2D)
  -> encoder (2 layers)
  -> decoder + decoder_pos_embed (1 layer)
  -> action_head -> normalized actions [1,12,2]   [planned CPU ORT]
  -> inverse action normalization -> physical [v,w]
```

`ACTConfig` 的关键值：`vision_backbone=resnet18`、`dim_model=128`、`dim_feedforward=512`、`n_heads=4`、`n_encoder_layers=2`、`n_decoder_layers=1`、`chunk_size=12`、`latent_dim=16`、`n_action_steps=1`、`temporal_ensemble_coeff=0.01`。

官方导出器类名是 `BPU_ACTPolicy_VisionEncoder` 和 `BPU_ACTPolicy_TransformerLayers`，对应文件 `export_bpu_actpolicy.py`。官方模型在单路图像、固定 batch=1 下作为 M1.3 参考，**不能直接照搬完整导出命令**：它原本尝试将两段都编译给 BPU，我们将独立导出动作头为 ORT CPU ONNX。还需检查它的状态输入、batch 假设及视觉/状态归一化数据。

## 4. 当前必须保留的 CUDA 兼容性风险

本次锁定的 D-Robotics fork 在 `pyproject.toml` 中声明 `torch>=2.2.1,<2.7`，并采用旧版 `lerobot.common.*` API。**RTX 5060 属于 Blackwell (sm_120)，早期 PyTorch 2.6/cu124 二进制一般不具备该 GPU 所需的完整计算支持；需使用支持 sm_120 的 CUDA 12.8+ 构建（通常 PyTorch 2.7+）。** 因而 Git commit 固定 ≠ 该 fork 原样安装即可在 RTX 5060 CUDA 上训练。

当前先执行不依赖 Torch 的源代码检查，以及隔离环境中的 CPU smoke。M1.2 再按实际本机 Torch、TorchVision 和 CUDA 版本决定采用**经过验证的依赖上调/兼容性补丁**，或分离一个旧版导出环境与较新 GPU 训练环境，严禁混用导致 checkpoint 结构不一致。

不要直接在现有 CUDA/Conda 环境里运行 `pip install -e external/lerobot` 覆盖可用的 GPU 依赖。必要时新建独立环境；直到 CUDA 前向实际成功前，不宣称 GPU 可用。

## 5. M1.1 完成与未完成的范围

已通过上游源码核查：源版本号、数据集格式、关键 ACT 类/字段、官方导出类；可运行的本地检查器和不依赖外部框架的单元测试已加入本仓库。**尚未在开发者实际机器克隆上游或安装其依赖；没有训练、ONNX 导出、X5 实机测试。** 下一阶段 M1.2 是真正实例化瘦身 ACT、初始化与前向数值验证，确认运行环境可用。
