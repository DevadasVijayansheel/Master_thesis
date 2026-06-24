from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def lateral_velocity_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize lateral base velocity for differential-drive motion."""

    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 1])
