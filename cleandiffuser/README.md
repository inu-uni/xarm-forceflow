# CleanDiffuser 与 ForceFlow

这个目录可单独放到 GPU 服务器上使用。`cleandiffuser/` 是第三方 CleanDiffuser 源码，`forceflow/` 是本项目的数据处理、配置、模型和训练代码，`server/` 是本项目的 xArm 推理服务。

## 安装

为本项目准备独立的 Python 环境。Python、PyTorch 和 CUDA 的安装见 [CleanDiffuser 文档](cleandiffuser/README.md)。激活环境后，在本 README 所在的外层目录执行：

```bash
python -m pip install -e ./cleandiffuser
python -m pip install omegaconf wandb websockets==15.0.1 msgpack==1.1.2
```

## 训练与推理

从 [鸡蛋配置](forceflow/configs/egg_config.yaml) 或 [草莓配置](forceflow/configs/strawberry_config.yaml) 手动复制一份配置，填写本机的数据、归一化文件、输出路径和 GPU 编号。运行命令时留在外层目录。

```bash
python -m forceflow.train --config forceflow/configs/egg_config.local.yaml

python -u -m server.forceflow_server \
  --config forceflow/configs/egg_config.local.yaml \
  --checkpoint /data/xarm/outputs/forceflow_pick_place_egg.v5/last.ckpt \
  --device cuda:0 --host 0.0.0.0 --port 10093
```

以上以鸡蛋为例。两个任务的数据准备和完整命令见 [项目 README](../README.md)。
