"""Adapt a LeRobot policy to xArm deploy.server.PolicyProtocol.

Based on xarm_toolkit/deploy/openpi_server.py. Observation names follow
xArm's scripts/convert_to_lerobot.py; images arrive as [wrist, fixed].

Run from the independent LeRobot repository:
    python -u -m server.lerobot_server --checkpoint /path/to/checkpoints/last
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference

from .server import VLAServer


class LeRobotXArmPolicy:
    """Load a local LeRobot checkpoint and return one xArm action per request."""

    def __init__(self, checkpoint: str, device: str = "cuda"):
        self.ckpt_dir = Path(checkpoint).expanduser().resolve()
        if (self.ckpt_dir / "pretrained_model").is_dir():
            self.ckpt_dir /= "pretrained_model"
        self.device = torch.device(device)
        self._load_model()

    def _load_model(self):
        # Require local trained weights; never interpret a missing path as a Hub ID.
        for filename in ("config.json", "model.safetensors"):
            if not (self.ckpt_dir / filename).is_file():
                raise FileNotFoundError(self.ckpt_dir / filename)

        print(f"Loading config: {self.ckpt_dir / 'config.json'}", flush=True)
        self.config = PreTrainedConfig.from_pretrained(self.ckpt_dir)
        self.config.device = str(self.device)

        # This adapter follows the two-camera, 7D dataset produced by xArm.
        expected_images = {"observation.wrist_image", "observation.image"}
        if set(self.config.image_features) != expected_images:
            raise ValueError(
                f"Expected image keys {expected_images}, got {set(self.config.image_features)}"
            )
        if (
            tuple(self.config.input_features["observation.state"].shape) != (7,)
            or tuple(self.config.output_features["action"].shape) != (7,)
        ):
            raise ValueError("The xArm adapter requires 7D observation.state and 7D action.")

        print(f"Importing policy: {self.config.type}", flush=True)
        policy_cls = get_policy_class(self.config.type)
        print(f"Loading model and weights on {self.device} ...", flush=True)
        self.policy = policy_cls.from_pretrained(self.ckpt_dir, config=self.config)
        self.policy.eval()
        self.policy.reset()
        print("Model loaded.", flush=True)

        print("Loading saved preprocessor and postprocessor ...", flush=True)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.config,
            pretrained_path=str(self.ckpt_dir),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        print(f"LeRobot {self.config.type} XArm policy ready.", flush=True)

    def predict_action(self, **kwargs) -> dict:
        """Accept HWC uint8 RGB images, instruction and 7D state; return (1, 7)."""
        images = kwargs["images"]
        instruction = kwargs["instruction"]
        state = np.array(kwargs["state"], dtype=np.float32, copy=True)
        if len(images) != 2 or state.shape != (7,):
            raise ValueError("Expected images=[wrist, fixed] and state with shape (7,).")
        received_info = {
            key: (len(value) if key == "images" else value)
            for key, value in kwargs.items()
        }
        print(f"Inference request received (images shown as count): {received_info}", flush=True)

        observation = {"observation.state": state}
        for key, image in zip(("observation.wrist_image", "observation.image"), images):
            # Collector uses cv2.resize before saving. Use the checkpoint's CHW shape.
            _, height, width = self.config.image_features[key].shape
            observation[key] = cv2.resize(image, (width, height))

        # CoinFT fields are optional and detected independently from the request.
        for side in ("left", "right"):
            request_key = f"coinft_{side}"
            if request_key in kwargs:
                wrench = np.array(kwargs[request_key], dtype=np.float32, copy=True)
                if wrench.shape != (6,):
                    raise ValueError(f"Expected {request_key} with shape (6,), got {wrench.shape}.")
                observation[f"observation.{request_key}"] = wrench

        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda")
            if self.device.type == "cuda" and self.config.use_amp
            else nullcontext(),
        ):
            # LeRobot: HWC uint8 -> BCHW float [0, 1]; instruction -> task.
            observation = prepare_observation_for_inference(
                observation, self.device, task=instruction, robot_type="xarm6"
            )
            observation = self.preprocessor(observation)
            # LeRobot maintains observation history and the remaining action chunk.
            print(f"Inference input fields: {list(observation.keys())}", flush=True)
            action = self.policy.select_action(observation)
            action = self.postprocessor(action)

        actions = action.detach().cpu().float().numpy()
        if actions.shape != (1, 7) or not np.isfinite(actions).all():
            raise ValueError("Expected one finite 7D action from the policy.")
        print(f"Inference done, actions shape: {actions.shape}", flush=True)
        return {"actions": actions}

    def reset(self):
        """Clear LeRobot policy history and queued actions for a new run."""
        self.policy.reset()
        print("Policy state reset.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Serve a LeRobot policy for the xArm WebSocket client")
    parser.add_argument("--checkpoint", required=True, help="Local checkpoint or pretrained_model directory")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda, cuda:1 or cpu")
    parser.add_argument("--host", default="0.0.0.0", help="Server bind address")
    parser.add_argument("--port", type=int, default=10093, help="Server port")
    args = parser.parse_args()

    policy = LeRobotXArmPolicy(checkpoint=args.checkpoint, device=args.device)
    server = VLAServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata={"model": policy.config.type},
    )
    server.run()


if __name__ == "__main__":
    main()
