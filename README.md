# xarm-forceflow

本仓库汇集 xArm 6 抓取鸡蛋和草莓实验使用的三个完整代码库，便于一起获取。三个库分别安装、分别运行，各自使用独立的 Python 环境。机械臂机器运行 xArm Toolkit，GPU 推理服务器运行 LeRobot 或 CleanDiffuser，按所用模型选择对应服务。

## 代码目录与部署位置

| 代码库 | 仓库目录 | 运行机器 | 用途 |
| --- | --- | --- | --- |
| xArm Toolkit | `iffyuan-XArm-Toolkit/` | 连接机械臂的机器 | 控制 xArm、读取 RealSense 相机和 CoinFT、遥操作、采集数据，并运行真机部署客户端。[安装与使用](iffyuan-XArm-Toolkit/README.md) |
| LeRobot 0.6.1 | `lerobot/lerobot/` | GPU 推理服务器 | 外层 `lerobot/` 下独立安装和运行。[安装与使用](lerobot/README.md) |
| CleanDiffuser | `cleandiffuser/cleandiffuser/` | GPU 推理服务器 | 外层 `cleandiffuser/` 下独立安装和运行。[安装与使用](cleandiffuser/README.md) |

部署时，机械臂端的客户端把相机图像、机器人状态和按需启用的 CoinFT 数据发送给推理服务器，再执行服务返回的动作。LeRobot 和 CleanDiffuser 即使部署在同一台服务器上，也分别使用各自的环境。xArm Toolkit 自带的 LeRobot 0.5.2 用于 Toolkit 内部的 LeRobot 工作流。

## 实验新增内容

- **LeRobot** 在 `lerobot/server/` 增加了面向 xArm 的推理服务。`lerobot_server.py` 加载 LeRobot checkpoint 和预处理、后处理组件，将机械臂端发来的观测映射为 LeRobot 策略输入。`server.py` 和 `msgpack_numpy.py` 负责 WebSocket 通信和 NumPy 数据序列化。[服务说明](lerobot/server/README.md)
- **CleanDiffuser** 在 `cleandiffuser/forceflow/` 增加了 ForceFlow 实验代码。数据处理代码放在 `data/`，训练配置和归一化参数放在 `configs/`。`dataset.py` 和 `normalizer.py` 处理 xArm 采集的 Zarr 数据与归一化，`model.py` 和 `train.py` 提供模型构建与训练入口。[cleandiffuser/server/](cleandiffuser/server/) 提供 GPU 推理服务。鸡蛋 v5 和草莓 v1 各有对应的训练 YAML 和归一化 JSON。[ForceFlow 源码](cleandiffuser/forceflow/)

## 源码来源与许可证

| 目录 | 源码基线 |
| --- | --- |
| `iffyuan-XArm-Toolkit/` | [inu-uni/iffyuan-XArm-Toolkit](https://github.com/inu-uni/iffyuan-XArm-Toolkit) `1918f57` |
| `lerobot/lerobot/` | [huggingface/lerobot](https://github.com/huggingface/lerobot) `7e241bd`，保留本地源码改动 |
| `cleandiffuser/cleandiffuser/` | [JokerESC/CleanDiffuser](https://github.com/JokerESC/CleanDiffuser) `b6df692` |

各组件沿用随附的许可证与版权声明，包括 [LeRobot](lerobot/lerobot/LICENSE)、[CleanDiffuser](cleandiffuser/cleandiffuser/LICENCE.txt) 和 [CoinFT](iffyuan-XArm-Toolkit/xarm_toolkit/sensors/coinft/LICENSE)。xArm Toolkit 的 [包元数据](iffyuan-XArm-Toolkit/pyproject.toml) 声明 MIT。

## 实验复现

下面分别给出鸡蛋 v5 和草莓 v1 的命令。ForceFlow 使用原始 Zarr 和双路 CoinFT，LeRobot π0 基线使用转换后的无力数据。把命令中的 `XARM_IP`、`GPU_SERVER_IP`、`/dev/ttyACM0` 和 `/data/xarm/` 换成实际地址、串口和服务器目录。

### 1. 采集与转换｜机械臂机器

在 `iffyuan-XArm-Toolkit/` 下激活 xArm 环境，按任务执行对应命令。采集命令保留了实验中的 `--episodes 150`，已记录的 LeRobot 数据集各使用了 100 个 episode。

#### 鸡蛋 v5

```bash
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

#### 草莓 v1

```bash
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

进入外层 `cleandiffuser/` 并激活 CleanDiffuser 环境。从子目录 `./cleandiffuser` 安装上游库，训练和推理命令仍在外层目录执行。

```bash
python -m pip install -e ./cleandiffuser
python -m pip install omegaconf wandb websockets==15.0.1 msgpack==1.1.2
```

手动复制 [egg_config.yaml](cleandiffuser/forceflow/configs/egg_config.yaml) 为 `forceflow/configs/egg_config.local.yaml`，复制 [strawberry_config.yaml](cleandiffuser/forceflow/configs/strawberry_config.yaml) 为 `forceflow/configs/strawberry_config.local.yaml`。只修改下面列出的字段，保留模板里的其他训练参数。单卡运行时，把 `devices` 改成实际使用的 GPU，例如 `[0]`。

#### 鸡蛋 v5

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

#### 草莓 v1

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

### 3. 训练 LeRobot π0 基线｜GPU 服务器

进入外层 `lerobot/` 并激活 LeRobot 环境。从子目录 `./lerobot` 安装上游库，训练和推理命令仍在外层目录执行。训练命令沿用实验里的六卡参数。GPU 不同时，调整 `--gpu_ids`、`--num_processes` 和适合显存的 `--batch_size`。

```bash
python -m pip install -e './lerobot[training,pi]'
python -m pip install websockets==15.0.1 msgpack==1.1.2
```

#### 鸡蛋 v5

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

#### 草莓 v1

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

按任务和模型选择一条命令。ForceFlow 在 `cleandiffuser/` 的环境中运行，LeRobot 在 `lerobot/` 的环境中运行。将 `--checkpoint` 改成实际要评估的文件或目录。LeRobot checkpoint 要保留完整的 `pretrained_model/` 及其处理器文件。[LeRobot 服务说明](lerobot/server/README.md)

#### 鸡蛋 v5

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

#### 草莓 v1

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

在 `iffyuan-XArm-Toolkit/` 的环境中按任务和后端选一条。ForceFlow 用 `10093` 并启用 CoinFT，LeRobot π0 用 `10094`。首次联调用下面的 `--max-steps 5`，确认动作符合预期后再调整。

#### 鸡蛋 v5

```bash
# ForceFlow
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10093 \
  --instruction "pick up the egg and place it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --coinft --coinft.port /dev/ttyACM0 --max-steps 5

# LeRobot π0
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10094 \
  --instruction "pick up the egg and place it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --max-steps 5
```

#### 草莓 v1

```bash
# ForceFlow
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10093 \
  --instruction "Pick up the strawberry and put it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --coinft --coinft.port /dev/ttyACM0 --max-steps 5

# LeRobot π0
python scripts/deploy_vla.py \
  --ip XARM_IP --server-host GPU_SERVER_IP --server-port 10094 \
  --instruction "Pick up the strawberry and put it on the plate" \
  --action-mode delta_eef --gripper-mode continuous --gripper-range 250 840 \
  --max-steps 5
```
