"""Train the dual-CoinFT ForceFlow policy from an xArm Zarr dataset."""

import argparse
import json
import os
from pathlib import Path

import pytorch_lightning as L
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from torchvision.transforms.v2 import Normalize, Resize

from forceflow.data.dataset import XArmDataset
from forceflow.model import build_policy


def load_config(path):
    """Load a YAML or JSON training configuration."""
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        return OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class DatasetWrapper:
    """Apply ForceFlow image preprocessing and build a Lightning batch."""

    def __init__(self, dataset, image_size=224):
        self.dataset = dataset
        self.normalize = Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.resize = Resize((image_size, image_size))

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image_arm = self.normalize(self.resize(item["obs"]["rgb_arm"].float()))
        image_fix = self.normalize(self.resize(item["obs"]["rgb_fix"].float()))
        observation = {
            "image_arm": image_arm,
            "image_fix": image_fix,
            "lowdim": item["obs"]["pos"].float(),
            "force": item["obs"]["force"].float(),
        }
        return {"x0": item["action"].float(), "condition_cfg": observation}


def main():
    parser = argparse.ArgumentParser(description="Train ForceFlow on an xArm Zarr dataset")
    parser.add_argument("--config", required=True, help="YAML or JSON configuration path")
    parser.add_argument("--normalizer-path", help="Normalizer JSON path (overrides the configuration)")
    args = parser.parse_args()
    cfg = load_config(args.config)

    devices = cfg.get("devices", [0])
    seed = int(cfg.get("seed", 0))
    ckpt_path = cfg.get("ckpt_path", "") or None
    dataset_path = cfg["dataset_path"]
    normalizer_path = args.normalizer_path if args.normalizer_path is not None else cfg["normalizer_path"]
    work_dir = Path(cfg["work_dir"])
    horizon = int(cfg.get("horizon", cfg.get("Ta", 64)))
    image_size = int(cfg.get("image_size", 224))
    To = int(cfg.get("To", 2))
    T_force = int(cfg.get("T_force", 10))
    if To != 2 or T_force != 10:
        raise ValueError("The current ForceFlow model requires To=2 and T_force=10")

    L.seed_everything(seed)
    policy = build_policy(horizon=horizon, image_size=image_size)
    dataset = XArmDataset(
        file_path=dataset_path,
        normalizer_path=normalizer_path,
        To=To,
        Ta=horizon,
        T_force=T_force,
    )
    dataloader = torch.utils.data.DataLoader(
        DatasetWrapper(dataset, image_size=image_size),
        batch_size=int(cfg.get("batch_size", 64)),
        num_workers=int(cfg.get("num_workers", 8)),
        persistent_workers=bool(cfg.get("use_persistent_workers", True)),
        shuffle=bool(cfg.get("shuffle", True)),
    )

    checkpoint = ModelCheckpoint(
        dirpath=work_dir,
        every_n_train_steps=int(cfg.get("checkpoint_every_n_steps", 5000)),
        save_top_k=int(cfg.get("save_top_k", -1)),
        save_last=bool(cfg.get("save_last", True)),
    )
    loggers = [CSVLogger(save_dir=str(work_dir), name="lightning")]
    wandb_cfg = cfg.get("wandb", {})
    if wandb_cfg.get("enable", False):
        if wandb_cfg.get("offline", True):
            os.environ["WANDB_MODE"] = "offline"
        loggers.insert(0, WandbLogger(
            project=str(wandb_cfg.get("project", "clean_diffuser")),
            entity=wandb_cfg.get("entity"),
            name=str(wandb_cfg.get("name", "forceflow")),
            save_dir=str(work_dir),
            log_model=bool(wandb_cfg.get("log_model", False)),
        ))

    trainer = L.Trainer(
        devices=devices,
        max_steps=int(cfg.get("max_steps", 30000)),
        callbacks=[checkpoint],
        precision=cfg.get("precision", "bf16-mixed"),
        strategy="auto",
        accumulate_grad_batches=int(cfg.get("accumulate_grad_batches", 1)),
        default_root_dir=work_dir,
        log_every_n_steps=int(cfg.get("log_every_n_steps", 50)),
        logger=loggers,
    )

    print(f"\nTask: {cfg.get('task')}")
    print(f"Horizon: {horizon}, To: {To}, T_force: {T_force}")
    print(f"Work Dir: {work_dir}")
    print(f"Dataset Path: {dataset_path}")
    print(f"Normalizer Path: {normalizer_path}\n")
    trainer.fit(policy, dataloader, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
