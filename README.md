# xarm-forceflow 项目说明

本仓库为 forceflow 模型 与 $\pi_0$ 基线模型在 xArm 6 机械臂上测试夹取鸡蛋和草莓的实验复现代码。
forceflow 原仓库见 [JokerESC/CleanDiffuser](https://github.com/JokerESC/ForceFlow)。
forceflow 论文见 [ForceFlow: Learning to Feel and Act via Contact-Driven Flow Matching](https://arxiv.org/abs/2605.11048)。


## 实验目的

- 测试 forceflow 含力模型在 xArm 6 上的抓取性能，验证其在夹取鸡蛋和草莓任务上的有效性。
- 对比 forceflow 与 $\pi_0$ 基线模型在同一机械臂和任务上的表现，分析含力模型的优势。

## 仓库作用

提供完整的实验复现代码，包括数据的采集、处理和模型的训练与部署，便于其他研究者在相同或类似环境下进行验证和扩展。

## 仓库代码说明

本仓库中根目录下包含三个主要代码库：

1. **iffyuan-XArm-Toolkit**：用于控制 xArm 机械臂，是本体代码。来源于 [inu-uni/iffyuan-XArm-Toolkit](https://github.com/inu-uni/iffyuan-XArm-Toolkit)。
2. **lerobot**：用于在 GPU 推理服务器上训练和部署基线模型 $\pi_0$ 。来源于 [huggingface/lerobot](https://github.com/huggingface/lerobot)。
3. **cleandiffuser**：用于在 GPU 推理服务器上训练和部署 forceflow 模型。来源于 [JokerESC/CleanDiffuser](https://github.com/JokerESC/CleanDiffuser)。

仓库本体与模型环境分离基于以下考量：

三个仓库所需的依赖环境严重冲突，无法安装在同一台机器的同一环境中。xArm Toolkit 需要在机械臂端运行，依赖于 ROS、xArm SDK 和 CoinFT 驱动；LeRobot 和 CleanDiffuser 需要在 GPU 推理服务器上运行，依赖于 PyTorch 等深度学习库。为了保证实验复现的可行性和稳定性，三个仓库分别独立安装和运行。

此外，部署模型需要消耗大量 GPU 资源，控制 XArm 机械臂的电脑不一定安装有足够用的显卡，故通常需要在另一台 GPU 服务器上运行模型推理服务。xArm Toolkit 通过 WebSocket 与 GPU 服务器通信，发送相机图像、机器人状态和 CoinFT 数据，并接收模型返回的动作指令。

## 代码目录与部署位置

注意仓库中三个代码库只是放在一起，并非同一环境，使用的时候分开使用，不需要保持目录结构。

| 代码库 | 仓库目录 | 运行机器 | 用途 |
| --- | --- | --- | --- |
| xArm Toolkit | `iffyuan-XArm-Toolkit/` | 连接机械臂的机器 | 控制 xArm、读取 RealSense 相机和 CoinFT、遥操作、采集数据，并运行真机部署客户端。[安装与使用](iffyuan-XArm-Toolkit/README.md) |
| LeRobot | `lerobot/` | GPU 推理服务器 | 外层 `lerobot/` 下独立安装和运行。[安装与使用](lerobot/README.md) |
| CleanDiffuser | `cleandiffuser/` | GPU 推理服务器 | 外层 `cleandiffuser/` 下独立安装和运行。[安装与使用](cleandiffuser/README.md) |

部署时，机械臂端的客户端把相机图像、机器人状态和按需启用的 CoinFT 数据发送给推理服务器，再执行服务返回的动作。LeRobot 和 CleanDiffuser 即使部署在同一台服务器上，也分别使用各自的环境。xArm Toolkit 自带的 LeRobot 0.5.2 用于 Toolkit 内部的 LeRobot 工作流。

## 实验新增内容

- **LeRobot** 仓库中 `lerobot/lerobot/` 是 LeRobot 仓库源代码。`lerobot/server/` 是新增的面向 xArm 的推理服务。[服务说明](lerobot/server/README.md)
- **CleanDiffuser** 仓库中 `cleandiffuser/cleandiffuser/` 是 CleanDiffuser 仓库源代码。`cleandiffuser/forceflow/` 是新增的 ForceFlow 实验代码。`cleandiffuser/server/` 是新增的面向 xArm 的推理服务。

## 源码来源与许可证

| 目录 | 源码基线 |
| --- | --- |
| `iffyuan-XArm-Toolkit/` | [inu-uni/iffyuan-XArm-Toolkit](https://github.com/inu-uni/iffyuan-XArm-Toolkit) `1918f57` |
| `lerobot/lerobot/` | [huggingface/lerobot](https://github.com/huggingface/lerobot) `7e241bd`，保留本地源码改动 |
| `cleandiffuser/cleandiffuser/` | [JokerESC/CleanDiffuser](https://github.com/JokerESC/CleanDiffuser) `b6df692` |

各组件沿用随附的许可证与版权声明，包括 [LeRobot](lerobot/lerobot/LICENSE)、[CleanDiffuser](cleandiffuser/cleandiffuser/LICENCE.txt) 和 [CoinFT](iffyuan-XArm-Toolkit/xarm_toolkit/sensors/coinft/LICENSE)。xArm Toolkit 的 [包元数据](iffyuan-XArm-Toolkit/pyproject.toml) 声明 MIT。

## Conda 环境配置

**将三个代码库分别放到运行它们的机器上，每个库使用与目录同名的 Conda 环境。** 把完整的 `iffyuan-XArm-Toolkit/` 放到连接机械臂、相机和 CoinFT 的电脑上。把完整的外层 `lerobot/` 和 `cleandiffuser/` 放到 GPU 服务器上。三个目录可以独立存放，保留各自的内部结构即可。

以下命令从各代码库的父目录开始执行。后续采集、训练和部署时，进入对应的外层目录并激活环境即可。

### xArm Toolkit｜机械臂电脑

先安装 xArm Toolkit 和通信依赖，再安装该目录内置的 LeRobot。[仓库安装说明](iffyuan-XArm-Toolkit/README.md)

```bash
cd iffyuan-XArm-Toolkit
conda create -n iffyuan-XArm-Toolkit python=3.12 -y
conda activate iffyuan-XArm-Toolkit
pip install -e .
cd lerobot && pip install -e . && cd ..
```

### LeRobot｜GPU 服务器

在包含 `server/` 的外层 `lerobot/` 目录安装内层源码和推理服务依赖。[仓库安装说明](lerobot/README.md)

```bash
cd lerobot
conda create -n lerobot python=3.12 -y
conda activate lerobot
python -m pip install -e './lerobot[training,pi]'
python -m pip install websockets==15.0.1 msgpack==1.1.2
```

### CleanDiffuser｜GPU 服务器

在包含 `forceflow/` 和 `server/` 的外层 `cleandiffuser/` 目录安装内层源码和实验依赖。[仓库安装说明](cleandiffuser/README.md)

```bash
cd cleandiffuser
conda create -n cleandiffuser python=3.10 -y
conda activate cleandiffuser
python -m pip install -e ./cleandiffuser
python -m pip install omegaconf wandb websockets==15.0.1 msgpack==1.1.2
```

## 实验复现

下面分别给出夹取鸡蛋和夹取草莓的命令。ForceFlow 使用原始 Zarr 和双路 CoinFT，LeRobot $\pi_0$ 基线使用转换后的无力数据。把命令中的 `XARM_IP`、`GPU_SERVER_IP`、`/dev/ttyACM0` 和 `/data/xarm/` 换成实际地址、串口和服务器目录。

### 1. 采集与转换｜机械臂机器

在 `iffyuan-XArm-Toolkit/` 下按任务执行对应命令。只训练 ForceFlow 时，完成采集后即可传输 Zarr。采集命令保留了实验中的 `--episodes 150`，已记录的 LeRobot 数据集各使用了 100 个 episode。

#### 鸡蛋

```bash
conda activate iffyuan-XArm-Toolkit
python scripts/data/collect_data.py --ip XARM_IP \
  --dataset datasets/pick_place_egg.v5.zarr --episodes 150 --cam-mode rgb --save-video \
  --gripper-mode continuous --gripper-range 250 840 \
  --coinft --coinft.port /dev/ttyACM0

python scripts/data/convert_to_lerobot.py \
  --input datasets/pick_place_egg.v5.zarr \
  --output lerobot_datasets/pick_place_egg_no_force.v5

python scripts/data/verify_lerobot.py \
  --path lerobot_datasets/pick_place_egg_no_force.v5 \
  --repo-id xarm6_pick_place_egg_no_force.v5
```

#### 草莓

```bash
conda activate iffyuan-XArm-Toolkit
python scripts/data/collect_data.py --ip XARM_IP \
  --dataset datasets/pick_place_strawberry.v1.zarr --episodes 150 --cam-mode rgb --save-video \
  --gripper-mode continuous --gripper-range 250 840 \
  --coinft --coinft.port /dev/ttyACM0

python scripts/data/convert_to_lerobot.py \
  --input datasets/pick_place_strawberry.v1.zarr \
  --output lerobot_datasets/pick_place_strawberry_no_force.v1

python scripts/data/verify_lerobot.py \
  --path lerobot_datasets/pick_place_strawberry_no_force.v1 \
  --repo-id xarm6_pick_place_strawberry_no_force.v1
```

转换脚本会提示输入下表中的 repo ID 和 task。两组都填 `30` FPS、robot type `xarm6`，选择实验使用的 100 个 episode，再选固定相机、腕部相机、位置加夹爪状态、动作加夹爪动作这四项。原始 Zarr 继续保留 CoinFT 数据，供 ForceFlow 使用。

| 任务 | repo ID | task |
| --- | --- | --- |
| 鸡蛋 v5 | `xarm6_pick_place_egg_no_force.v5` | `pick up the egg and place it on the plate` |
| 草莓 v1 | `xarm6_pick_place_strawberry_no_force.v1` | `Pick up the strawberry and put it on the plate` |

把原始 `.zarr` 目录复制到 GPU 服务器的 `/data/xarm/datasets/zarr/`，把转换后的 LeRobot 数据集目录复制到 `/data/xarm/datasets/lerobot/`。下文直接使用这两个路径。[采集与转换说明](iffyuan-XArm-Toolkit/README.md)

### 2. 训练 ForceFlow｜GPU 服务器

进入外层 `cleandiffuser/`，执行 `conda activate cleandiffuser`。

手动复制 [egg_config.yaml](cleandiffuser/forceflow/configs/egg_config.yaml) 为 `forceflow/configs/egg_config.local.yaml`，复制 [strawberry_config.yaml](cleandiffuser/forceflow/configs/strawberry_config.yaml) 为 `forceflow/configs/strawberry_config.local.yaml`。只修改下面列出的字段，保留模板里的其他训练参数。单卡运行时，把 `devices` 改成实际使用的 GPU，例如 `[0]`。

#### 鸡蛋

`forceflow/configs/egg_config.local.yaml` 中需要改的字段

```yaml
devices: [0, 1, 2, 3, 4, 5]
dataset_path: /data/xarm/datasets/zarr/pick_place_egg.v5.zarr
normalizer_path: forceflow/configs/egg_normalizer.local.json
work_dir: /data/xarm/outputs/forceflow_pick_place_egg.v5
```

从当前 Zarr 生成归一化文件，然后训练。

```bash
python -m forceflow.data.normalizer \
  --dataset /data/xarm/datasets/zarr/pick_place_egg.v5.zarr \
  --output forceflow/configs/egg_normalizer.local.json

python -m forceflow.train --config forceflow/configs/egg_config.local.yaml
```

#### 草莓

`forceflow/configs/strawberry_config.local.yaml` 中需要改的字段

```yaml
devices: [0, 1, 2, 3, 4, 5]
dataset_path: /data/xarm/datasets/zarr/pick_place_strawberry.v1.zarr
normalizer_path: forceflow/configs/strawberry_normalizer.local.json
work_dir: /data/xarm/outputs/forceflow_pick_place_strawberry.v1
```

从当前 Zarr 生成归一化文件，然后训练。

```bash
python -m forceflow.data.normalizer \
  --dataset /data/xarm/datasets/zarr/pick_place_strawberry.v1.zarr \
  --output forceflow/configs/strawberry_normalizer.local.json

python -m forceflow.train --config forceflow/configs/strawberry_config.local.yaml
```

### 3. 训练 LeRobot $\pi_0$ 基线｜GPU 服务器

进入外层 `lerobot/`，执行 `conda activate lerobot`。训练命令沿用实验里的六卡参数。GPU 不同时，调整 `--gpu_ids`、`--num_processes` 和适合显存的 `--batch_size`。

#### 鸡蛋

```bash
accelerate launch --multi_gpu --gpu_ids 0,1,2,3,4,5 \
  --num_processes 6 --mixed_precision bf16 \
  --module lerobot.scripts.lerobot_train \
  --dataset.repo_id=xarm6_pick_place_egg_no_force.v5 \
  --dataset.root=/data/xarm/datasets/lerobot/pick_place_egg_no_force.v5 \
  --policy.type=pi0 --policy.pretrained_path=lerobot/pi0_base \
  --policy.device=cuda --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true --policy.train_expert_only=true \
  --policy.push_to_hub=false \
  --output_dir=/data/xarm/outputs/pi0_pick_place_egg_no_force.v5 \
  --job_name=pi0_pick_place_egg_no_force.v5 \
  --batch_size=43 --num_workers=6 --steps=40000 \
  --save_freq=600 --log_freq=100 \
  --wandb.enable=true --wandb.project=xarm \
  --wandb.disable_artifact=true --wandb.mode=offline
```

#### 草莓

```bash
accelerate launch --multi_gpu --gpu_ids 0,1,2,3,4,5 \
  --num_processes 6 --mixed_precision bf16 \
  --module lerobot.scripts.lerobot_train \
  --dataset.repo_id=xarm6_pick_place_strawberry_no_force.v1 \
  --dataset.root=/data/xarm/datasets/lerobot/pick_place_strawberry_no_force.v1 \
  --policy.type=pi0 --policy.pretrained_path=lerobot/pi0_base \
  --policy.device=cuda --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true --policy.train_expert_only=true \
  --policy.push_to_hub=false \
  --output_dir=/data/xarm/outputs/pi0_pick_place_strawberry_no_force.v1 \
  --job_name=pi0_pick_place_strawberry_no_force.v1 \
  --batch_size=43 --num_workers=6 --steps=40000 \
  --save_freq=600 --log_freq=100 \
  --wandb.enable=true --wandb.project=xarm \
  --wandb.disable_artifact=true --wandb.mode=offline
```

### 4. 启动推理｜GPU 服务器

按任务和模型选择一条命令。ForceFlow 在外层 `cleandiffuser/` 中执行 `conda activate cleandiffuser`，LeRobot 在外层 `lerobot/` 中执行 `conda activate lerobot`。将 `--checkpoint` 改成实际要评估的文件或目录。LeRobot checkpoint 要保留完整的 `pretrained_model/` 及其处理器文件。

#### 鸡蛋

```bash
# ForceFlow
python -u -m server.forceflow_server \
  --config forceflow/configs/egg_config.local.yaml \
  --checkpoint /data/xarm/outputs/forceflow_pick_place_egg.v5/last.ckpt \
  --device cuda:0 --host 0.0.0.0 --port 10093

# LeRobot π0
python -u -m server.lerobot_server \
  --checkpoint /data/xarm/outputs/pi0_pick_place_egg_no_force.v5/checkpoints/last \
  --device cuda --host 0.0.0.0 --port 10094
```

#### 草莓

```bash
# ForceFlow
python -u -m server.forceflow_server \
  --config forceflow/configs/strawberry_config.local.yaml \
  --checkpoint /data/xarm/outputs/forceflow_pick_place_strawberry.v1/last.ckpt \
  --device cuda:0 --host 0.0.0.0 --port 10093

# LeRobot π0
python -u -m server.lerobot_server \
  --checkpoint /data/xarm/outputs/pi0_pick_place_strawberry_no_force.v1/checkpoints/last \
  --device cuda --host 0.0.0.0 --port 10094
```

### 5. 部署到 xArm｜机械臂机器

在 `iffyuan-XArm-Toolkit/` 中执行 `conda activate iffyuan-XArm-Toolkit`，按任务和后端选一条。ForceFlow 用 `10093` 并启用 CoinFT，LeRobot π0 用 `10094`。

#### 鸡蛋

```bash
# ForceFlow
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10093 \
  --instruction "pick up the egg and place it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --coinft --coinft.port /dev/ttyACM0 --max-steps 1200

# LeRobot π0
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10094 \
  --instruction "pick up the egg and place it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --max-steps 1200
```

#### 草莓

```bash
# ForceFlow
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10093 \
  --instruction "Pick up the strawberry and put it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --coinft --coinft.port /dev/ttyACM0 --max-steps 1200

# LeRobot π0
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10094 \
  --instruction "Pick up the strawberry and put it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --max-steps 1200
```
