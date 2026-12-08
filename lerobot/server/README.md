# xArm → LeRobot 推理服务

本目录是本项目的 LeRobot 推理适配器，与上游源码目录 `lerobot/lerobot/` 并列。GPU 端使用独立的 LeRobot 环境。

## 文件来源与修改范围

| 文件 | 来源与用途 |
| --- | --- |
| `msgpack_numpy.py` | 原样复制 xArm 同名文件，传输 NumPy 数组。 |
| `server.py` | 复制 xArm 同名文件；只调整包内导入、将日志替换为 `print(..., flush=True)`，并在端口绑定成功后打印 `READY`。握手、ping/infer、响应结构沿用原代码。 |
| `lerobot_server.py` | 参照 xArm `openpi_server.py`，将 OpenPI 模型加载、输入转换、推理替换为 LeRobot 接口；文件末尾提供启动入口。 |
| `__init__.py` | 使目录可作为 Python 包启动。 |

旧的 `start.py`、`ws_server.py` 和旧版适配器已移除。现在用
`python -m server.lerobot_server` 启动。

## GPU 机器启动

在 GPU 机器上进入本项目的外层 `lerobot/`，激活 LeRobot 环境后执行：

```bash
python -m pip install -e './lerobot[training,diffusion,pi]'
python -m pip install websockets==15.0.1 msgpack==1.1.2

python -u -m server.lerobot_server \
  --checkpoint /data/xarm/outputs/dp_pick_place_egg.v1/checkpoints/last \
  --host 0.0.0.0 \
  --port 10093 \
  --device cuda
```

`--checkpoint` 可以指向 `last`，也可以直接指向其中的 `pretrained_model/`。
上面的通信依赖版本直接沿用 xArm 的 `pyproject.toml`。
LeRobot 的 `common/train_utils.py::save_checkpoint` 将模型和预处理器保存到
`pretrained_model/`；服务读取其中的 `config.json`、`model.safetensors`、
`policy_preprocessor.json`、`policy_postprocessor.json` 及处理器所引用的统计量文件。
因此应保留完整目录。

模型类型来自 `config.json`，通过 `get_policy_class(config.type)` 选择，未写死为 DP。
DP 依赖对应 LeRobot 的 `diffusion` extra；Pi0.5 依赖 `pi` extra。
若训练环境缺少对应依赖，在外层 lerobot 目录按需要执行
`python -m pip install -e './lerobot[diffusion]'` 或 `python -m pip install -e './lerobot[pi]'`。

依次出现配置加载、模型加载、处理器加载的输出后，以下输出表示端口已成功监听：

```text
READY: listening on 0.0.0.0:10093
```

xArm 端填写 GPU 服务器的可达 IP 和同一个端口；`0.0.0.0` 是服务器绑定地址。
服务自身输出均为 `print(..., flush=True)`；LeRobot 内部的输出由 LeRobot 原代码产生。

## 输入和推理依据

映射直接对应 xArm 的 `scripts/convert_to_lerobot.py` 和
`deploy/robot_deploy.py`，没有根据名称猜测或自动重命名：

| xArm 请求 | LeRobot 输入 |
| --- | --- |
| `images[0]`：臂上相机 | `observation.wrist_image` |
| `images[1]`：固定相机 | `observation.image` |
| `state`：goal_pos 六维 + 二值夹爪 | `observation.state`，七维 |
| `instruction` | `task`，由模型保存的预处理器决定如何使用 |
| `coinft_left`（可选） | `observation.coinft_left`，六维左右传感器左侧力/力矩 |
| `coinft_right`（可选） | `observation.coinft_right`，六维左右传感器右侧力/力矩 |

左右 CoinFT 字段独立检测：请求中提供哪一侧，服务就将哪一侧加入观测字典；
未提供的字段不会生成。每个字段要求 shape `(6,)`，顺序为 Fx、Fy、Fz、Mx、My、Mz，
前三项单位 N，后三项单位 Nm。是否能被策略实际使用取决于 checkpoint 的输入特征和
预处理配置；仅传输字段不会改变模型结构或训练时使用的输入。

图像约定为 RGB、HWC、uint8。xArm 采集器使用 `cv2.resize` 保存训练图像；
服务使用相同操作，尺寸取 checkpoint 的图像特征 `(C, H, W)`。
然后复用 LeRobot 的 `prepare_observation_for_inference` 转成 BCHW、float32、
`[0, 1]`，并补齐 batch 维。归一化和文本处理继续由 checkpoint 保存的
preprocessor 完成，动作反归一化由 postprocessor 完成。

推理顺序：

```text
xArm 请求 → 图像缩放 → prepare_observation_for_inference
          → 保存的 preprocessor → policy.select_action
          → 保存的 postprocessor → float32 NumPy actions (1, 7)
```

`select_action` 是 LeRobot 的逐步执行接口：DP 在其中维护观测历史和动作队列；
Pi0.5 同样维护待执行动作队列。原 xArm 循环只执行 `actions[0]`，所以每次返回
一条动作；队列未耗尽时不重新生成整个动作块。

本适配器针对上述两相机、七维状态、七维动作的数据约定。
DP 与 Pi0.5 使用各自的 LeRobot 实现，不能据此认定任意 VLA checkpoint 都符合
xArm 的输入和动作语义。采集脚本 `scripts/collect_data.py` 使用 `delta_eef`；
使用该数据训练的策略，机器人端也应选择 `--action-mode delta_eef`。

## 沿用原通信层的运行边界

一次服务进程用于一个机器人、一个连续 episode。原 `server.py` 没有 episode
重置消息，也不隔离不同连接的策略状态；初始化时调用一次 `policy.reset()`。
开始新的 episode（机器人复位或换任务）时，应重启本服务，清空策略缓存。
连接断开重连本身不会重置缓存。Pi0.5 的 RTC 模式不适用于这里的 `select_action` 接口。

当前 LeRobot 的 `PI05Policy.from_pretrained` 在部分加载异常时会打印错误并返回模型，
因此 Pi0.5 启动时还需确认其权重加载输出没有报错；`READY` 仅证明服务端口已监听。

本地没有 GPU 服务器上的 checkpoint，真实权重加载、推理结果和机器人执行需在远程环境确认。
