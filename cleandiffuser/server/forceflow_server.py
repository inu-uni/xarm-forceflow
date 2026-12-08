"""Serve a dual-CoinFT ForceFlow policy using single-step observations."""

import argparse
from collections import deque

import cv2
import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from forceflow.model import build_policy
from forceflow.data.normalizer import load_normalizers
from forceflow.train import load_config
from .server import VLAServer


class ForceFlowPolicy:
    """Keep observation history and return one action from each predicted chunk."""

    def __init__(self, config, checkpoint, normalizer_path, device, image_width, image_height):
        self.device = torch.device(device)
        self.horizon = int(config["horizon"])
        self.Ta = int(config["Ta"])
        self.To = int(config.get("To", 2))
        self.T_force = int(config.get("T_force", 10))
        self.image_size = int(config.get("image_size", 224))
        self.image_width = image_width
        self.image_height = image_height
        if self.To != 2 or self.T_force != 10:
            raise ValueError("The current ForceFlow model requires To=2 and T_force=10")
        if not 1 <= self.Ta <= self.horizon:
            raise ValueError("Ta must be between 1 and horizon")

        print(f"Loading checkpoint: {checkpoint}", flush=True)
        self.policy = build_policy(horizon=self.horizon, image_size=self.image_size)
        self.policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
        self.policy = self.policy.to(self.device).eval()
        print(f"Loading normalizer: {normalizer_path}", flush=True)
        self.normalizers = load_normalizers(normalizer_path)
        self.resize = Resize((self.image_size, self.image_size))
        self.normalize = Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.reset()
        print(f"ForceFlow policy ready on {self.device}: horizon={self.horizon}, Ta={self.Ta}", flush=True)

    def reset(self):
        """Clear both observation history and the pending action chunk."""
        self.image_arm = deque(maxlen=self.To)
        self.image_fix = deque(maxlen=self.To)
        self.states = deque(maxlen=self.To)
        self.forces = deque(maxlen=self.T_force)
        self.actions = deque()
        print("ForceFlow observation history and action queue reset.", flush=True)

    def _image_tensor(self, image):
        # Match the collector's saved image size before the training resize.
        image = cv2.resize(image, (self.image_width, self.image_height))
        image = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return self.normalize(self.resize(torch.from_numpy(image).to(self.device)))

    def _append_observation(self, images, state, coinft_left, coinft_right):
        image_arm = self._image_tensor(images[0])
        image_fix = self._image_tensor(images[1])
        state = np.asarray(state, dtype=np.float32)
        lowdim = np.concatenate((self.normalizers["pos"].normalize(state[:6]), state[6:7]))
        force = np.concatenate((
            self.normalizers["coinft_left"].normalize(np.asarray(coinft_left, dtype=np.float32)),
            self.normalizers["coinft_right"].normalize(np.asarray(coinft_right, dtype=np.float32)),
        ))
        lowdim = torch.as_tensor(lowdim, dtype=torch.float32, device=self.device)
        force = torch.as_tensor(force, dtype=torch.float32, device=self.device)

        if not self.states:
            self.image_arm.extend([image_arm] * self.To)
            self.image_fix.extend([image_fix] * self.To)
            self.states.extend([lowdim] * self.To)
            self.forces.extend([force] * self.T_force)
        else:
            self.image_arm.append(image_arm)
            self.image_fix.append(image_fix)
            self.states.append(lowdim)
            self.forces.append(force)

    def predict_action(self, images, state, coinft_left, coinft_right, **kwargs):
        """Accept wrist/base RGB images, state and both sensors for one step."""
        received = {"images": len(images), "state": state,
                    "coinft_left": coinft_left, "coinft_right": coinft_right, **kwargs}
        print(f"Inference request received (images shown as count): {received}", flush=True)
        self._append_observation(images, state, coinft_left, coinft_right)

        if not self.actions:
            condition = {
                "image_arm": torch.stack(tuple(self.image_arm)).unsqueeze(0),
                "image_fix": torch.stack(tuple(self.image_fix)).unsqueeze(0),
                "lowdim": torch.stack(tuple(self.states)).unsqueeze(0),
                "force": torch.stack(tuple(self.forces)).unsqueeze(0),
            }
            print(f"Inference input fields: {list(condition.keys())}", flush=True)
            prior = torch.zeros((1, self.horizon, 19), device=self.device)
            with torch.inference_mode():
                prediction, _ = self.policy.sample(
                    prior, solver="euler", sample_steps=20,
                    condition_cfg=condition, use_ema=False, w_cfg=1.0,
                )
            prediction = prediction[0].detach().cpu().float().numpy()
            arm = self.normalizers["action"].unnormalize(prediction[:, :6])
            left = self.normalizers["coinft_left"].unnormalize(prediction[:, 7:13])
            right = self.normalizers["coinft_right"].unnormalize(prediction[:, 13:19])
            for i in range(self.Ta):
                action = np.concatenate((arm[i], prediction[i, 6:7])).astype(np.float32)
                self.actions.append((action, left[i].astype(np.float32), right[i].astype(np.float32)))
            print(f"Inference done, prediction shape: {prediction.shape}, queued: {len(self.actions)}", flush=True)

        action, left, right = self.actions.popleft()
        return {
            "actions": action[None, :],
            "predicted_coinft_left": left[None, :],
            "predicted_coinft_right": right[None, :],
        }


def main():
    parser = argparse.ArgumentParser(description="Serve a ForceFlow checkpoint over WebSocket")
    parser.add_argument("--config", required=True, help="Training YAML or JSON configuration")
    parser.add_argument("--checkpoint", required=True, help="Lightning checkpoint path")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda:0")
    parser.add_argument("--host", default="0.0.0.0", help="Server bind address")
    parser.add_argument("--port", type=int, default=10093, help="Server port")
    parser.add_argument("--image-width", type=int, default=320, help="Dataset image width before model resize")
    parser.add_argument("--image-height", type=int, default=240, help="Dataset image height before model resize")
    args = parser.parse_args()

    config = load_config(args.config)
    policy = ForceFlowPolicy(
        config, args.checkpoint, config["normalizer_path"], args.device,
        args.image_width, args.image_height,
    )
    server = VLAServer(
        policy=policy, host=args.host, port=args.port,
        metadata={"model": "forceflow", "horizon": policy.horizon, "Ta": policy.Ta},
    )
    server.run()


if __name__ == "__main__":
    main()
