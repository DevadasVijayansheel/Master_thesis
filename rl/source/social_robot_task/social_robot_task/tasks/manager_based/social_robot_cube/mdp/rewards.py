from __future__ import annotations

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg


def base_to_cube_distance_tanh(
    env,
    std: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Dense reward for moving the robot base near the cube."""

    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[object_cfg.name]
    distance = torch.norm((cube.data.root_pos_w - robot.data.root_pos_w)[:, :2], dim=1)
    return 1.0 - torch.tanh(distance / std)


def base_to_cube_standoff_tanh(
    env,
    stop_distance: float,
    cube_size: float,
    std: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Reward stopping at a target distance from the cube face."""

    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[object_cfg.name]
    distance_to_center = torch.norm((cube.data.root_pos_w - robot.data.root_pos_w)[:, :2], dim=1)
    target_center_distance = stop_distance + 0.5 * cube_size
    distance_error = torch.abs(distance_to_center - target_center_distance)
    return 1.0 - torch.tanh(distance_error / std)


def base_to_cube_heading_tanh(
    env,
    std: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Reward facing the cube before driving."""

    from .observations import object_heading_error

    heading_error = torch.abs(object_heading_error(env, robot_cfg, object_cfg).squeeze(-1))
    return 1.0 - torch.tanh(heading_error / std)


def base_to_cube_success_bonus(
    env,
    threshold: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Sparse reward when the robot reaches the cube neighborhood."""

    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[object_cfg.name]
    distance = torch.norm((cube.data.root_pos_w - robot.data.root_pos_w)[:, :2], dim=1)
    return (distance < threshold).float()


def base_to_cube_standoff_success_bonus(
    env,
    stop_distance: float,
    cube_size: float,
    distance_tolerance: float,
    heading_tolerance: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Sparse reward when the robot is stopped near the cube face and facing it."""

    from .observations import object_heading_error

    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[object_cfg.name]
    distance_to_center = torch.norm((cube.data.root_pos_w - robot.data.root_pos_w)[:, :2], dim=1)
    target_center_distance = stop_distance + 0.5 * cube_size
    distance_ok = torch.abs(distance_to_center - target_center_distance) < distance_tolerance
    heading_ok = torch.abs(object_heading_error(env, robot_cfg, object_cfg).squeeze(-1)) < heading_tolerance
    return (distance_ok & heading_ok).float()


def lateral_velocity_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize lateral base velocity for differential-drive motion."""

    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 1])
