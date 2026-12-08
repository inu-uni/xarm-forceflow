"""ForceFlow model with dual CoinFT history and continuous gripper actions.

The input condition has image_arm, image_fix, lowdim and force fields. Force
contains left then right CoinFT values for each observation in the history.
Each predicted step contains pose delta (6), gripper (1), left wrench (6),
and right wrench (6).
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from cleandiffuser.diffusion import ContinuousRectifiedFlow
from cleandiffuser.nn_condition import IdentityCondition
from cleandiffuser.nn_condition.resnets import ResNet18
from cleandiffuser.nn_diffusion import DiT1d


class MultiViewResnetWithLowdimObsSeqCondition(IdentityCondition):
    """Encode dual camera images, robot state and dual CoinFT history."""

    def __init__(
        self,
        image_sz: int = 224,
        in_channel: int = 3,
        lowdim: int = 7,
        force_dim: int = 12,
        T_force: int = 10,
        image_emb_dim: int = 256,
        lowdim_emb_dim: int = 64,
        force_emb_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__(dropout)
        self.T_force = T_force
        self.force_dim = force_dim

        self.resnet18_arm = ResNet18(image_sz=image_sz, in_channel=in_channel, emb_dim=image_emb_dim)
        self.resnet18_fix = ResNet18(image_sz=image_sz, in_channel=in_channel, emb_dim=image_emb_dim)
        self.lowdim_mlp = nn.Sequential(
            nn.Linear(lowdim, lowdim_emb_dim), nn.SiLU(), nn.Linear(lowdim_emb_dim, lowdim_emb_dim)
        )
        self.force_mlp = nn.Sequential(
            nn.Linear(T_force * force_dim, force_emb_dim), nn.SiLU(), nn.Linear(force_emb_dim, force_emb_dim)
        )

    def forward(self, condition: Dict[str, torch.Tensor], mask: Optional[torch.Tensor] = None):
        image_arm = condition["image_arm"]
        image_fix = condition["image_fix"]
        lowdim = condition["lowdim"]
        force = condition["force"]

        b, To = image_arm.shape[0], image_arm.shape[1]
        image_arm = image_arm.reshape(b * To, *image_arm.shape[-3:])
        image_fix = image_fix.reshape(b * To, *image_fix.shape[-3:])
        image_feat_arm = self.resnet18_arm(image_arm).reshape(b, To, -1)
        image_feat_fix = self.resnet18_fix(image_fix).reshape(b, To, -1)

        force_feat = self.force_mlp(force.reshape(b, -1))
        lowdim_feat = self.lowdim_mlp(lowdim).reshape(b, -1)

        return {
            "vec_condition": torch.cat([lowdim_feat, force_feat], dim=-1),
            "seq_condition": torch.cat([image_feat_arm, image_feat_fix], dim=-1),
            "seq_condition_mask": None,
        }


def build_policy(horizon: int, image_size: int = 224) -> ContinuousRectifiedFlow:
    """Build the ForceFlow policy for To=2 and T_force=10."""
    nn_condition = MultiViewResnetWithLowdimObsSeqCondition(
        image_sz=image_size,
        in_channel=3,
        lowdim=7,
        force_dim=12,
        T_force=10,
        image_emb_dim=256,
        lowdim_emb_dim=64,
        force_emb_dim=128,
        dropout=0.0,
    )
    nn_diffusion = DiT1d(
        x_dim=19,
        x_seq_len=horizon,
        vec_emb_dim=256,
        seq_emb_dim=512,
        d_model=384,
        n_heads=6,
        depth=12,
        head_type="mlp",
        use_cross_attn=True,
        adaLN_on_cross_attn=True,
        timestep_emb_type="untrainable_fourier",
        timestep_emb_params={"scale": 0.2},
    )
    return ContinuousRectifiedFlow(nn_diffusion=nn_diffusion, nn_condition=nn_condition)
