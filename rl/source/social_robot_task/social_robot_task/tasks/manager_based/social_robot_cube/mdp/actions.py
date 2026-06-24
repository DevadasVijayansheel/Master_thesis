from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


class SocialRobotJointPositionAction(ActionTerm):
    """Map three normalized actions to real arm, rod, and parallel-gripper joint targets."""

    cfg: SocialRobotJointPositionActionCfg
    _asset: Articulation

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        arm_id, arm_name = self._asset.find_joints(cfg.arm_joint_name)
        rod_id, rod_name = self._asset.find_joints(cfg.rod_joint_name)
        left_id, left_name = self._asset.find_joints(cfg.left_gripper_joint_name)
        right_id, right_name = self._asset.find_joints(cfg.right_gripper_joint_name)

        if len(arm_id) != 1:
            raise ValueError(f"Expected one arm joint match for {cfg.arm_joint_name}, got {len(arm_id)}")
        if len(rod_id) != 1:
            raise ValueError(f"Expected one rod joint match for {cfg.rod_joint_name}, got {len(rod_id)}")
        if len(left_id) != 1:
            raise ValueError(
                f"Expected one left gripper joint match for {cfg.left_gripper_joint_name}, got {len(left_id)}"
            )
        if len(right_id) != 1:
            raise ValueError(
                f"Expected one right gripper joint match for {cfg.right_gripper_joint_name}, got {len(right_id)}"
            )

        self._joint_ids = [arm_id[0], rod_id[0], left_id[0], right_id[0]]
        self._joint_names = [arm_name[0], rod_name[0], left_name[0], right_name[0]]

        limits = torch.tensor(
            [cfg.arm_limits, cfg.rod_limits, cfg.gripper_limits],
            dtype=torch.float32,
            device=self.device,
        )
        self._lower = limits[:, 0].unsqueeze(0)
        self._upper = limits[:, 1].unsqueeze(0)
        self._scale = (self._upper - self._lower) * 0.5
        self._offset = (self._upper + self._lower) * 0.5

        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 4, device=self.device)

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        normalized_actions = torch.clamp(actions, -1.0, 1.0)
        bounded_actions = normalized_actions * self._scale + self._offset

        self._processed_actions[:, 0] = bounded_actions[:, 0]
        self._processed_actions[:, 1] = bounded_actions[:, 1]
        self._processed_actions[:, 2] = bounded_actions[:, 2]
        self._processed_actions[:, 3] = bounded_actions[:, 2]

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0


@configclass
class SocialRobotJointPositionActionCfg(ActionTermCfg):
    """Bounded joint-position action for the social robot arm, rod, and parallel gripper."""

    class_type: type[ActionTerm] = SocialRobotJointPositionAction

    arm_joint_name: str = "arm_joint"
    rod_joint_name: str = "carbon_rod_joint"
    left_gripper_joint_name: str = "silicon_gripper_left"
    right_gripper_joint_name: str = "silicon_gripper_right"

    arm_limits: tuple[float, float] = (0.0, 0.785)
    rod_limits: tuple[float, float] = (0.0, 0.5)
    gripper_limits: tuple[float, float] = (-0.015, 0.012)
