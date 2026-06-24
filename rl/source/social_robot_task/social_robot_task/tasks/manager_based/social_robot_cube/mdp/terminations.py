from __future__ import annotations

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg


def reached_cube(
    env,
    threshold: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Terminate when the robot base reaches the cube neighborhood."""

    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[object_cfg.name]
    distance = torch.norm((cube.data.root_pos_w - robot.data.root_pos_w)[:, :2], dim=1)
    return distance < threshold


def reached_cube_standoff(
    env,
    stop_distance: float,
    cube_size: float,
    distance_tolerance: float,
    heading_tolerance: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Terminate when the robot stops near the cube face while facing it."""

    from .observations import object_heading_error

    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[object_cfg.name]
    distance_to_center = torch.norm((cube.data.root_pos_w - robot.data.root_pos_w)[:, :2], dim=1)
    target_center_distance = stop_distance + 0.5 * cube_size
    distance_ok = torch.abs(distance_to_center - target_center_distance) < distance_tolerance
    heading_ok = torch.abs(object_heading_error(env, robot_cfg, object_cfg).squeeze(-1)) < heading_tolerance
    return distance_ok & heading_ok
