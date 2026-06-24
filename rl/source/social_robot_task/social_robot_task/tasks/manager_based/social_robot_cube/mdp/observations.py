from __future__ import annotations

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat


def object_position_in_robot_yaw_frame(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Cube position relative to the robot, expressed in the robot yaw frame."""

    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[object_cfg.name]
    rel_pos_w = cube.data.root_pos_w - robot.data.root_pos_w
    return quat_apply_inverse(yaw_quat(robot.data.root_quat_w), rel_pos_w)


def object_heading_error(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Signed heading error from robot forward direction to the cube."""

    rel_pos_b = object_position_in_robot_yaw_frame(env, robot_cfg, object_cfg)
    return torch.atan2(rel_pos_b[:, 1], rel_pos_b[:, 0]).unsqueeze(-1)


def object_distance(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Planar distance from robot base to cube."""

    rel_pos_b = object_position_in_robot_yaw_frame(env, robot_cfg, object_cfg)
    return torch.norm(rel_pos_b[:, :2], dim=1, keepdim=True)

