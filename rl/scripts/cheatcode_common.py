"""Small helpers shared by the social-robot cheat-code scripts."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from isaaclab.actuators import ImplicitActuatorCfg


REPO_ROOT = Path(__file__).resolve().parents[3]
SOCIAL_ROBOT_TASK_SOURCE = REPO_ROOT / "social_robot" / "rl" / "source" / "social_robot_task"

MANIPULATOR_ACTION_SLICE = slice(2, 5)
CASTER_SWIVEL_JOINT_NAMES = ["caster_joint_left_joint", "caster_joint_right_joint"]
PASSIVE_ROLLING_JOINT_NAMES = ["gripper_joint", "small_leftt_wheel_joint", "small_right_wheel_joint"]


def register_social_robot_tasks() -> None:
    if str(SOCIAL_ROBOT_TASK_SOURCE) not in sys.path:
        sys.path.insert(0, str(SOCIAL_ROBOT_TASK_SOURCE))

    import social_robot_task.tasks  # noqa: F401


def disable_demo_resets(env_cfg, keep_reset_terminations: bool) -> None:
    if keep_reset_terminations or env_cfg.terminations is None:
        return

    for term_name in ("time_out", "reached_cube_standoff", "base_contact"):
        if hasattr(env_cfg.terminations, term_name):
            setattr(env_cfg.terminations, term_name, None)

    env_cfg.episode_length_s = 24.0 * 60.0 * 60.0


def disable_manipulator_actions(env_cfg) -> None:
    if hasattr(env_cfg.actions, "joint_position"):
        env_cfg.actions.joint_position = None


def configure_caster_stabilizers(env_cfg, stiffness: float, damping: float, effort: float) -> None:
    robot_cfg = env_cfg.scene.robot
    if "passive" in robot_cfg.actuators:
        robot_cfg.actuators["passive"].joint_names_expr = PASSIVE_ROLLING_JOINT_NAMES

    robot_cfg.actuators["caster_swivel"] = ImplicitActuatorCfg(
        joint_names_expr=CASTER_SWIVEL_JOINT_NAMES,
        effort_limit_sim=effort,
        velocity_limit_sim=8.0,
        stiffness=stiffness,
        damping=damping,
    )


def configure_fixed_cube_spawn(env_cfg, cube_x: float, cube_y: float) -> None:
    if env_cfg.events is None:
        return

    if hasattr(env_cfg.events, "reset_robot_base") and env_cfg.events.reset_robot_base is not None:
        env_cfg.events.reset_robot_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        env_cfg.events.reset_robot_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }

    if hasattr(env_cfg.events, "randomize_cube_pose") and env_cfg.events.randomize_cube_pose is not None:
        env_cfg.events.randomize_cube_pose.params["pose_range"] = {
            "x": (cube_x, cube_x),
            "y": (cube_y, cube_y),
            "z": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        env_cfg.events.randomize_cube_pose.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }


def blank_actions(env) -> torch.Tensor:
    return torch.zeros(
        env.unwrapped.num_envs,
        env.unwrapped.action_manager.total_action_dim,
        device=env.unwrapped.device,
    )


def normalized_joint_action(target: float, limits: tuple[float, float]) -> float:
    lower, upper = limits
    clamped_target = min(max(target, lower), upper)
    midpoint = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower)
    if half_range <= 0.0:
        return 0.0
    return min(max((clamped_target - midpoint) / half_range, -1.0), 1.0)


def smoothstep(alpha: float) -> float:
    alpha = min(max(alpha, 0.0), 1.0)
    return alpha * alpha * (3.0 - 2.0 * alpha)


def smooth_target(start: float, end: float, elapsed: float, duration: float) -> float:
    alpha = smoothstep(elapsed / max(duration, 1.0e-3))
    return start + (end - start) * alpha


def print_joint_names(env) -> None:
    robot = env.unwrapped.scene["robot"]
    joint_names = getattr(robot.data, "joint_names", None)
    if joint_names is None:
        print("Joint names are not exposed on robot.data in this IsaacLab build.")
        return

    print("Robot joints:")
    for index, joint_name in enumerate(joint_names):
        print(f"  [{index:02d}] {joint_name}")
