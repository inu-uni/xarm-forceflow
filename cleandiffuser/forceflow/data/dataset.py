"""ForceFlow dataset for xArm Zarr recordings with dual CoinFT."""

import numpy as np
import torch
import zarr
from cleandiffuser.utils import create_indices

from forceflow.data.normalizer import load_normalizers


class XArmDataset(torch.utils.data.Dataset):
    """Read episode-aware observations and 19-dimensional action targets."""

    def __init__(self, file_path, normalizer_path, To=2, Ta=64, T_force=10):
        self.root = zarr.open(str(file_path), mode="r")
        self.To, self.Ta, self.T_force = To, Ta, T_force
        self._episode_ends = self.root.meta.episode_ends[:]

        # Explicitly name either missing CoinFT field when opening the dataset.
        for name in ("coinft_left", "coinft_right"):
            if name not in self.root.data:
                raise KeyError(f"Missing required Zarr field: data/{name}")

        self.indices = create_indices(
            episode_ends=self._episode_ends,
            sequence_length=Ta + To - 1,
            pad_before=To - 1,
            pad_after=Ta - 1,
        )
        self.episode_idx = np.empty((len(self.indices),), dtype=int)
        for i in range(len(self.indices)):
            end_idx = self.indices[i][-1]
            self.episode_idx[i] = np.searchsorted(self._episode_ends, end_idx)

        self.size = self.root.data.pos.shape[0]
        self.normalizers = load_normalizers(normalizer_path)
        self._obs_meta = ("rgb_arm", "rgb_fix", "pos", "gripper_state")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx, end_idx = self.indices[idx]

        e_Ta = self.Ta - (self.To + self.Ta - 1 - sample_end_idx)
        action_6d = self.root.data.action[buffer_end_idx - e_Ta : buffer_end_idx]
        action_6d = self.normalizers["action"].normalize(action_6d)
        gripper_action = self.root.data.gripper_action[buffer_end_idx - e_Ta : buffer_end_idx]

        # ForceFlow uses the force at the next recorded step as the target.
        next_force_start_idx = buffer_end_idx - e_Ta + 1
        next_force_end_idx = buffer_end_idx + 1
        episode_idx = self.episode_idx[idx]
        episode_end_idx = self._episode_ends[episode_idx]
        predicted_forces = []
        for name in ("coinft_left", "coinft_right"):
            source = self.root.data[name]
            if next_force_end_idx > episode_end_idx:
                next_force = source[next_force_start_idx:episode_end_idx]
                pad_length = next_force_end_idx - episode_end_idx
                last_force = source[episode_end_idx - 1 : episode_end_idx]
                next_force = np.concatenate([next_force] + [last_force] * pad_length, axis=0)
            else:
                next_force = source[next_force_start_idx:next_force_end_idx]
            predicted_forces.append(self.normalizers[name].normalize(next_force))

        action = np.concatenate((action_6d, gripper_action, *predicted_forces), axis=-1)
        if self.To + self.Ta - 1 > sample_end_idx:
            action = np.pad(action, ((0, self.To + self.Ta - 1 - sample_end_idx), (0, 0)), mode="edge")
        assert action.shape[0] == self.Ta, f"{action.shape[0]} != {self.Ta}"

        observation = {}
        for name in self._obs_meta:
            x = self.root.data[name][buffer_start_idx : buffer_start_idx + self.To - sample_start_idx]
            if sample_start_idx > 0:
                if name in ("rgb_arm", "rgb_fix"):
                    x = np.pad(x, ((sample_start_idx, 0), (0, 0), (0, 0), (0, 0)), mode="edge")
                else:
                    x = np.pad(x, ((sample_start_idx, 0), (0, 0)), mode="edge")
            if name == "pos":
                x = self.normalizers["pos"].normalize(x).astype(np.float32)
            elif name in ("rgb_arm", "rgb_fix"):
                x = x.astype(np.float32) / 255.0
            elif name == "gripper_state":
                x = x.astype(np.float32)
            observation[name] = x

        force_end_idx = buffer_start_idx + self.To - sample_start_idx
        force_start_idx = force_end_idx - self.T_force
        episode_start_idx = 0 if episode_idx == 0 else self._episode_ends[episode_idx - 1]
        if force_start_idx < episode_start_idx:
            force_start_idx = episode_start_idx

        force_history = []
        for name in ("coinft_left", "coinft_right"):
            force_seq = self.root.data[name][force_start_idx:force_end_idx]
            if force_seq.shape[0] < self.T_force:
                pad_length = self.T_force - force_seq.shape[0]
                force_seq = np.pad(force_seq, ((pad_length, 0), (0, 0)), mode="edge")
            force_seq = self.normalizers[name].normalize(force_seq).astype(np.float32)
            assert force_seq.shape == (self.T_force, 6), f"{name} shape: {force_seq.shape}"
            force_history.append(force_seq)

        pos_with_gripper = np.concatenate((observation["pos"], observation["gripper_state"]), axis=-1)
        return {
            "obs": {
                "pos": torch.tensor(pos_with_gripper, dtype=torch.float32),
                "rgb_arm": torch.tensor(observation["rgb_arm"], dtype=torch.float32),
                "rgb_fix": torch.tensor(observation["rgb_fix"], dtype=torch.float32),
                "force": torch.tensor(np.concatenate(force_history, axis=-1), dtype=torch.float32),
            },
            "action": torch.tensor(action.astype(np.float32), dtype=torch.float32),
        }
