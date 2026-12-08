# LeRobot 与 xArm 推理服务

这个目录可单独放到 GPU 服务器上使用。`lerobot/` 是第三方 LeRobot 源码，`server/` 是本项目的 xArm 推理适配器。

## 安装

创建独立的 Python 3.12 或更高版本环境。激活环境后，在本 README 所在的外层目录执行：

```bash
python -m pip install -e './lerobot[training,pi]'
python -m pip install websockets==15.0.1 msgpack==1.1.2
```

需要 Diffusion Policy 时，可以额外安装 `python -m pip install -e './lerobot[diffusion]'`。LeRobot 本身的安装与训练选项见 [上游文档](lerobot/README.md)。

## 训练与推理

训练使用 `lerobot-train` 或 `accelerate launch`。在外层目录启动推理服务，并将 `--checkpoint` 替换为实际训练输出：

```bash
python -u -m server.lerobot_server \
  --checkpoint /data/xarm/outputs/pi0_pick_place_egg_no_force.v5/checkpoints/last \
  --device cuda --host 0.0.0.0 --port 10094
```

鸡蛋和草莓的完整训练命令见 [项目 README](../README.md)。输入格式和检查点要求见 [服务文档](server/README.md)。
