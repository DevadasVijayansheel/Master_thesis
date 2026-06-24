#!/usr/bin/env python3

"""Spawn the social robot cube task and run the same scripted pick logic."""

from __future__ import annotations

import argparse
import sys
import time

from isaaclab.app import AppLauncher


DRIVE_ACTION_SLICE = slice(0, 2)
MANIPULATOR_ACTION_SLICE = slice(2, 5)
ARM_LIMITS = (0.0, 0.785)
ARM_MIDPOINT = 0.5 * (ARM_LIMITS[0] + ARM_LIMITS[1])
ROD_LIMITS = (0.0, 0.5)
GRIPPER_LIMITS = (-0.015, 0.012)

parser = argparse.ArgumentParser(description="Spawn social robot, cube, and run the scripted cube pick demo.")
parser.add_argument("--task", type=str, default="SocialRobot-Cube-GroundTruth-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--mode", choices=["hold", "drive-to-cube", "pick-cube"], default="pick-cube")
parser.add_argument("--cube-x", type=float, default=0.8, help="Fixed cube x position [m].")
parser.add_argument("--cube-y", type=float, default=0.0, help="Fixed cube y position [m].")
parser.add_argument("--cube-length", type=float, default=0.05, help="Cube/box horizontal size along local x [m].")
parser.add_argument("--cube-width", type=float, default=0.05, help="Cube/box horizontal size along local y [m].")
parser.add_argument("--cube-height", type=float, default=0.05, help="Cube/box height; spawn height is left unchanged.")
parser.add_argument("--stop-distance", type=float, default=0.30, help="Distance from the smaller-width cube face [m].")
parser.add_argument("--distance-tolerance", type=float, default=0.015)
parser.add_argument("--heading-tolerance", type=float, default=0.10)
parser.add_argument("--wheel-radius", type=float, default=0.05)
parser.add_argument("--wheel-base", type=float, default=0.27)
parser.add_argument("--drive-scale", type=float, default=10.0)
parser.add_argument("--command-speed", type=float, default=0.18)
parser.add_argument("--drive-step-distance", type=float, default=0.04)
parser.add_argument("--drive-step-heading-tolerance", type=float, default=0.04)
parser.add_argument("--drive-step-correction-speed-scale", type=float, default=0.35)
parser.add_argument("--max-yaw-rate", type=float, default=1.0)
parser.add_argument("--heading-kp", type=float, default=1.8)
parser.add_argument("--line-heading-kp", type=float, default=1.5)
parser.add_argument("--line-lateral-kp", type=float, default=2.0)
parser.add_argument("--left-wheel-sign", type=float, default=1.0)
parser.add_argument("--right-wheel-sign", type=float, default=1.0)
parser.add_argument("--yaw-sign", type=float, default=1.0)
parser.add_argument("--rod-retract-target", type=float, default=0.0)
parser.add_argument("--gripper-open-target", type=float, default=GRIPPER_LIMITS[0])
parser.add_argument("--gripper-close-target", type=float, default=GRIPPER_LIMITS[1])
parser.add_argument("--gripper-success-tolerance", type=float, default=0.002)
parser.add_argument("--gripper-grasp-min-closure", type=float, default=0.010)
parser.add_argument("--track-ready-remaining-tolerance", type=float, default=0.03)
parser.add_argument("--track-ready-lateral-tolerance", type=float, default=0.03)
parser.add_argument("--track-ready-heading-tolerance", type=float, default=0.12)
parser.add_argument("--align-duration", type=float, default=0.8)
parser.add_argument("--lower-duration", type=float, default=1.5)
parser.add_argument("--close-duration", type=float, default=1.0)
parser.add_argument("--lift-duration", type=float, default=1.2)
parser.add_argument("--print-interval", type=float, default=0.5)
parser.add_argument("--list-joints", action="store_true", default=False)
parser.add_argument(
    "--keep-reset-terminations",
    action="store_true",
    default=False,
    help="Keep task terminations enabled. By default this demo disables them so the scene does not respawn.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from cheatcode_common import (
    blank_actions,
    configure_fixed_cube_spawn,
    disable_demo_resets,
    normalized_joint_action,
    print_joint_names,
    register_social_robot_tasks,
    smooth_target,
)
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, wrap_to_pi, yaw_quat
from isaaclab_tasks.utils.hydra import hydra_task_config


register_social_robot_tasks()


class PickPhase:
    DRIVE = "drive_to_cube"
    ALIGN = "align_cube_centerline"
    LOWER = "lower_arm_open_gripper"
    CLOSE = "close_gripper"
    LIFT = "lift_arm_closed_gripper"
    HOLD = "hold_lifted_grasp"


def _cube_face_half_extent(args_cli) -> float:
    """Use the smaller horizontal cube/box width for the standoff face."""

    return 0.5 * min(args_cli.cube_length, args_cli.cube_width)


def _cube_relative_pose(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    robot = env.unwrapped.scene["robot"]
    cube = env.unwrapped.scene["cube"]
    rel_pos_w = cube.data.root_pos_w - robot.data.root_pos_w
    rel_pos_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), rel_pos_w)
    distance = torch.norm(rel_pos_b[:, :2], dim=1)
    heading_error = torch.atan2(rel_pos_b[:, 1], rel_pos_b[:, 0])
    return rel_pos_b, distance, heading_error


def _expected_track_geometry(env, args_cli) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    robot = env.unwrapped.scene["robot"]
    cube = env.unwrapped.scene["cube"]
    if not hasattr(_expected_track_geometry, "start"):
        _expected_track_geometry.start = robot.data.root_pos_w[:, :2].clone()

    start = _expected_track_geometry.start.to(device=env.unwrapped.device)
    cube_xy = cube.data.root_pos_w[:, :2]
    to_cube = cube_xy - start
    length_to_cube = torch.norm(to_cube, dim=1).clamp_min(1.0e-6)
    direction = to_cube / length_to_cube.unsqueeze(-1)
    stop_offset = torch.full_like(length_to_cube, args_cli.stop_distance + _cube_face_half_extent(args_cli))
    stop_offset = torch.minimum(stop_offset, 0.9 * length_to_cube)
    end = cube_xy - direction * stop_offset.unsqueeze(-1)
    line_vec = end - start
    line_length = torch.norm(line_vec, dim=1).clamp_min(1.0e-6)
    line_dir = line_vec / line_length.unsqueeze(-1)
    return start, end, line_dir, line_length


def _trajectory_tracking_error(env, args_cli) -> dict[str, torch.Tensor]:
    robot = env.unwrapped.scene["robot"]
    _, distance, cube_heading_error = _cube_relative_pose(env)
    start, _, line_dir, line_length = _expected_track_geometry(env, args_cli)
    pos_xy = robot.data.root_pos_w[:, :2]

    progress = torch.sum((pos_xy - start) * line_dir, dim=1)
    left_normal = torch.stack((-line_dir[:, 1], line_dir[:, 0]), dim=1)
    lateral_error = torch.sum((pos_xy - start) * left_normal, dim=1)
    remaining_distance = torch.clamp(line_length - progress, min=0.0)

    _, _, robot_yaw = euler_xyz_from_quat(robot.data.root_quat_w)
    track_yaw = torch.atan2(line_dir[:, 1], line_dir[:, 0])
    heading_error = wrap_to_pi(track_yaw - robot_yaw)

    return {
        "lateral_error": lateral_error,
        "heading_error": heading_error,
        "remaining_distance": remaining_distance,
        "cube_distance": distance,
        "cube_heading_error": cube_heading_error,
    }


def _line_follow_command(env, args_cli):
    error = _trajectory_tracking_error(env, args_cli)
    if not hasattr(_line_follow_command, "next_step_progress"):
        _line_follow_command.next_step_progress = torch.full_like(
            error["remaining_distance"],
            args_cli.drive_step_distance,
        )

    _, _, _, line_length = _expected_track_geometry(env, args_cli)
    progress = torch.clamp(line_length - error["remaining_distance"], min=0.0)
    at_step_boundary = progress >= _line_follow_command.next_step_progress
    heading_needs_correction = torch.abs(error["heading_error"]) > args_cli.drive_step_heading_tolerance
    correcting_step = at_step_boundary & heading_needs_correction

    ready_for_next_step = at_step_boundary & ~heading_needs_correction
    if torch.any(ready_for_next_step):
        while torch.any(progress >= _line_follow_command.next_step_progress):
            _line_follow_command.next_step_progress = _line_follow_command.next_step_progress + args_cli.drive_step_distance
        _line_follow_command.next_step_progress = torch.minimum(_line_follow_command.next_step_progress, line_length)

    linear_speed = torch.full_like(error["cube_distance"], args_cli.command_speed)
    linear_speed = torch.where(
        correcting_step,
        linear_speed * args_cli.drive_step_correction_speed_scale,
        linear_speed,
    )
    linear_speed = torch.where(
        error["remaining_distance"] > args_cli.distance_tolerance,
        linear_speed,
        torch.zeros_like(linear_speed),
    )
    yaw_rate = (
        args_cli.line_heading_kp * error["heading_error"]
        - args_cli.line_lateral_kp * error["lateral_error"]
    )
    yaw_rate = torch.clamp(yaw_rate, min=-args_cli.max_yaw_rate, max=args_cli.max_yaw_rate)
    return linear_speed, yaw_rate, error


def _align_yaw_command(env, args_cli):
    _, distance, cube_center_heading = _cube_relative_pose(env)
    linear_speed = torch.zeros_like(distance)
    yaw_rate = torch.clamp(
        args_cli.heading_kp * cube_center_heading,
        min=-args_cli.max_yaw_rate,
        max=args_cli.max_yaw_rate,
    )
    yaw_rate = torch.where(
        torch.abs(cube_center_heading) < args_cli.heading_tolerance,
        torch.zeros_like(yaw_rate),
        yaw_rate,
    )
    return linear_speed, yaw_rate, distance, cube_center_heading


def _zero_base_command(env):
    _, distance, heading_error = _cube_relative_pose(env)
    return torch.zeros_like(distance), torch.zeros_like(distance), distance, heading_error


def _wheel_speeds_from_base_command(linear_speed: torch.Tensor, yaw_rate: torch.Tensor, args_cli):
    wheel_yaw_rate = args_cli.yaw_sign * yaw_rate
    left_linear = linear_speed - 0.5 * args_cli.wheel_base * wheel_yaw_rate
    right_linear = linear_speed + 0.5 * args_cli.wheel_base * wheel_yaw_rate
    left_wheel = args_cli.left_wheel_sign * left_linear / args_cli.wheel_radius
    right_wheel = args_cli.right_wheel_sign * right_linear / args_cli.wheel_radius
    return left_wheel, right_wheel


def _track_ready_for_arm_descent(error: dict[str, torch.Tensor], args_cli) -> bool:
    return (
        torch.abs(error["remaining_distance"][0]) < args_cli.track_ready_remaining_tolerance
        and torch.abs(error["lateral_error"][0]) < args_cli.track_ready_lateral_tolerance
        and torch.abs(error["heading_error"][0]) < args_cli.track_ready_heading_tolerance
    )


def _joint_position(env, joint_name: str) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    cache_name = f"{joint_name}_joint_id"
    if not hasattr(_joint_position, cache_name):
        joint_ids, _ = robot.find_joints(joint_name)
        if len(joint_ids) != 1:
            raise RuntimeError(f"Expected one joint named {joint_name}, found {len(joint_ids)}")
        setattr(_joint_position, cache_name, joint_ids[0])
    return robot.data.joint_pos[:, getattr(_joint_position, cache_name)]


def _joint_positions(env) -> dict[str, torch.Tensor]:
    robot = env.unwrapped.scene["robot"]
    if not hasattr(_joint_positions, "joint_ids"):
        joint_ids = {}
        for joint_name in ("arm_joint", "carbon_rod_joint", "silicon_gripper_left", "silicon_gripper_right"):
            ids, _ = robot.find_joints(joint_name)
            if len(ids) != 1:
                raise RuntimeError(f"Expected one joint named {joint_name}, found {len(ids)}")
            joint_ids[joint_name] = ids[0]
        _joint_positions.joint_ids = joint_ids
    return {
        joint_name: robot.data.joint_pos[:, joint_id]
        for joint_name, joint_id in _joint_positions.joint_ids.items()
    }


def _gripper_closed_success(joints: dict[str, torch.Tensor], args_cli) -> bool:
    left_travel = joints["silicon_gripper_left"][0].item() - args_cli.gripper_open_target
    right_travel = joints["silicon_gripper_right"][0].item() - args_cli.gripper_open_target
    left_grasped = left_travel >= args_cli.gripper_grasp_min_closure - args_cli.gripper_success_tolerance
    right_grasped = right_travel >= args_cli.gripper_grasp_min_closure - args_cli.gripper_success_tolerance
    return left_grasped and right_grasped


def _phase_elapsed() -> float:
    return time.time() - _cheatcode_actions.phase_start_time


def _set_phase(phase: str) -> None:
    _cheatcode_actions.phase = phase
    _cheatcode_actions.phase_start_time = time.time()


def _phase_targets(args_cli, phase: str) -> tuple[float, float, float]:
    elapsed = _phase_elapsed()
    arm_down_target = ARM_LIMITS[0]
    rod_target = args_cli.rod_retract_target

    if phase in (PickPhase.DRIVE, PickPhase.ALIGN):
        return ARM_MIDPOINT, rod_target, args_cli.gripper_open_target
    if phase == PickPhase.LOWER:
        arm_target = smooth_target(ARM_MIDPOINT, arm_down_target, elapsed, args_cli.lower_duration)
        return arm_target, rod_target, args_cli.gripper_open_target
    if phase == PickPhase.CLOSE:
        gripper_target = smooth_target(args_cli.gripper_open_target, args_cli.gripper_close_target, elapsed, args_cli.close_duration)
        return arm_down_target, rod_target, gripper_target
    if phase == PickPhase.LIFT:
        arm_target = smooth_target(arm_down_target, ARM_MIDPOINT, elapsed, args_cli.lift_duration)
        return arm_target, rod_target, args_cli.gripper_close_target
    return ARM_MIDPOINT, rod_target, args_cli.gripper_close_target


def _advance_phase_if_ready(env, args_cli, heading_error: torch.Tensor, tracking_error: dict[str, torch.Tensor] | None):
    phase = _cheatcode_actions.phase
    elapsed = _phase_elapsed()
    heading_abs = torch.abs(heading_error[0])

    if phase == PickPhase.DRIVE:
        if tracking_error is not None and tracking_error["remaining_distance"][0] < args_cli.distance_tolerance:
            _set_phase(PickPhase.ALIGN)
    elif phase == PickPhase.ALIGN:
        track_error = _trajectory_tracking_error(env, args_cli)
        if (
            heading_abs < args_cli.heading_tolerance
            and _track_ready_for_arm_descent(track_error, args_cli)
            and elapsed >= args_cli.align_duration
        ):
            _set_phase(PickPhase.LOWER)
    elif phase == PickPhase.LOWER:
        arm_pos = _joint_position(env, "arm_joint")
        if torch.abs(arm_pos[0] - ARM_LIMITS[0]) < 0.02 or elapsed >= args_cli.lower_duration:
            _set_phase(PickPhase.CLOSE)
    elif phase == PickPhase.CLOSE:
        joints = _joint_positions(env)
        if _gripper_closed_success(joints, args_cli) and elapsed >= args_cli.close_duration:
            _set_phase(PickPhase.LIFT)
        elif elapsed >= 3.0 * args_cli.close_duration:
            _set_phase(PickPhase.HOLD)
    elif phase == PickPhase.LIFT and elapsed >= args_cli.lift_duration:
        _set_phase(PickPhase.HOLD)


def _cheatcode_actions(env, args_cli):
    if not hasattr(_cheatcode_actions, "phase"):
        _set_phase(PickPhase.DRIVE)

    actions = blank_actions(env)
    phase = _cheatcode_actions.phase
    tracking_error = None

    if phase == PickPhase.DRIVE:
        linear_speed, yaw_rate, tracking_error = _line_follow_command(env, args_cli)
        _, distance, heading_error = _cube_relative_pose(env)
    elif phase == PickPhase.ALIGN:
        linear_speed, yaw_rate, distance, heading_error = _align_yaw_command(env, args_cli)
        tracking_error = _trajectory_tracking_error(env, args_cli)
    else:
        linear_speed, yaw_rate, distance, heading_error = _zero_base_command(env)

    left_wheel, right_wheel = _wheel_speeds_from_base_command(linear_speed, yaw_rate, args_cli)
    actions[:, DRIVE_ACTION_SLICE] = torch.stack(
        (
            torch.clamp(left_wheel / args_cli.drive_scale, -1.0, 1.0),
            torch.clamp(right_wheel / args_cli.drive_scale, -1.0, 1.0),
        ),
        dim=1,
    )

    if actions.shape[1] >= MANIPULATOR_ACTION_SLICE.stop:
        arm_target, rod_target, gripper_target = _phase_targets(args_cli, phase)
        actions[:, MANIPULATOR_ACTION_SLICE] = torch.tensor(
            [
                normalized_joint_action(arm_target, ARM_LIMITS),
                normalized_joint_action(rod_target, ROD_LIMITS),
                normalized_joint_action(gripper_target, GRIPPER_LIMITS),
            ],
            dtype=actions.dtype,
            device=actions.device,
        )
    else:
        arm_target = rod_target = gripper_target = float("nan")

    _advance_phase_if_ready(env, args_cli, heading_error, tracking_error)
    return actions, phase, left_wheel, right_wheel, distance, heading_error, tracking_error, arm_target, rod_target, gripper_target


def _hold_actions(env):
    return blank_actions(env)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    del agent_cfg
    env_cfg.scene.num_envs = args_cli.num_envs
    disable_demo_resets(env_cfg, args_cli.keep_reset_terminations)
    configure_fixed_cube_spawn(env_cfg, args_cli.cube_x, args_cli.cube_y)

    env = gym.make(args_cli.task, cfg=env_cfg)
    obs = env.reset()
    del obs

    print(
        "spawn-cube scripted controller ready: "
        f"mode={args_cli.mode}, cube=({args_cli.cube_x}, {args_cli.cube_y}), "
        f"cube_dims=({args_cli.cube_length}, {args_cli.cube_width}, {args_cli.cube_height}), "
        f"small_face_half_extent={_cube_face_half_extent(args_cli):.3f}, "
        f"action_dim={env.unwrapped.action_manager.total_action_dim}"
    )
    if args_cli.list_joints:
        print_joint_names(env)

    dt = env.unwrapped.step_dt
    last_print_time = 0.0

    while simulation_app.is_running():
        start_time = time.time()
        if args_cli.mode == "hold":
            actions = _hold_actions(env)
            phase = "hold"
            left_wheel = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
            right_wheel = torch.zeros_like(left_wheel)
            _, distance, heading_error = _cube_relative_pose(env)
            tracking_error = None
            arm_target = rod_target = gripper_target = float("nan")
        else:
            actions, phase, left_wheel, right_wheel, distance, heading_error, tracking_error, arm_target, rod_target, gripper_target = (
                _cheatcode_actions(env, args_cli)
            )

        if args_cli.print_interval > 0.0 and start_time - last_print_time >= args_cli.print_interval:
            joints = _joint_positions(env)
            message = (
                "spawn-cube controller: "
                f"phase={phase}, "
                f"left={left_wheel[0].item(): .3f} rad/s, "
                f"right={right_wheel[0].item(): .3f} rad/s, "
                f"dist={distance[0].item(): .3f} m, "
                f"heading={heading_error[0].item(): .3f} rad, "
                f"arm={joints['arm_joint'][0].item(): .3f}/{arm_target: .3f}, "
                f"rod={joints['carbon_rod_joint'][0].item(): .3f}/{rod_target: .3f}, "
                f"gripper=({joints['silicon_gripper_left'][0].item(): .3f}, "
                f"{joints['silicon_gripper_right'][0].item(): .3f})/{gripper_target: .3f}"
            )
            if phase in (PickPhase.CLOSE, PickPhase.LIFT, PickPhase.HOLD):
                message += f", close_success={_gripper_closed_success(joints, args_cli)}"
            if tracking_error is not None:
                message += (
                    f", remaining={tracking_error['remaining_distance'][0].item(): .3f} m, "
                    f"lateral={tracking_error['lateral_error'][0].item(): .3f} m, "
                    f"track_heading={tracking_error['heading_error'][0].item(): .3f} rad"
                )
            print(message)
            last_print_time = start_time

        env.step(actions)
        if args_cli.real_time:
            sleep_time = dt - (time.time() - start_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
