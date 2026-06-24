#!/usr/bin/env python3

"""Direct-control sandbox for driving to the cube and attempting a scripted grasp."""

import argparse
import sys
import time

from isaaclab.app import AppLauncher


DRIVE_ACTION_SLICE = slice(0, 2)
ARM_LIMITS = (0.0, 0.785)
ARM_MIDPOINT = 0.5 * (ARM_LIMITS[0] + ARM_LIMITS[1])
ROD_LIMITS = (0.0, 0.5)
GRIPPER_LIMITS = (-0.015, 0.012)

parser = argparse.ArgumentParser(description="Cheat-code controller for driving to and grasping the cube.")
_stop_after_align_override = None
if "--no-stop-after-align" in sys.argv:
    _stop_after_align_override = False
    sys.argv.remove("--no-stop-after-align")
if "--stop-after-align" in sys.argv:
    _stop_after_align_override = True
    sys.argv.remove("--stop-after-align")

parser.add_argument("--task", type=str, default="SocialRobot-Cube-GroundTruth-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--cube-x", type=float, default=0.8, help="Fixed cube x position [m].")
parser.add_argument("--cube-y", type=float, default=0.0, help="Fixed cube y position [m].")
parser.add_argument("--cube-size", type=float, default=0.05, help="Cube edge length [m].")
parser.add_argument("--stop-distance", type=float, default=0.31, help="Stop distance from cube face [m].")
parser.add_argument("--distance-tolerance", type=float, default=0.015)
parser.add_argument("--heading-tolerance", type=float, default=0.10)
parser.add_argument("--gripper-lateral-tolerance", type=float, default=0.015)
parser.add_argument("--gripper-forward-tolerance", type=float, default=0.02)
parser.add_argument("--gripper-z-tolerance", type=float, default=0.015)
parser.add_argument("--wheel-radius", type=float, default=0.05)
parser.add_argument("--wheel-base", type=float, default=0.27, help="Distance between drive wheels [m].")
parser.add_argument("--drive-scale", type=float, default=10.0, help="Action scale used by JointVelocityActionCfg.")
parser.add_argument("--command-speed", type=float, default=0.18, help="Line-follow forward speed [m/s].")
parser.add_argument("--drive-step-distance", type=float, default=0.04, help="Forward progress per correction step [m].")
parser.add_argument("--drive-step-heading-tolerance", type=float, default=0.04)
parser.add_argument("--drive-step-correction-speed-scale", type=float, default=0.35)
parser.add_argument("--max-forward-speed", type=float, default=0.35)
parser.add_argument("--max-yaw-rate", type=float, default=1.0)
parser.add_argument("--distance-kp", type=float, default=0.8)
parser.add_argument("--heading-kp", type=float, default=1.8)
parser.add_argument("--line-heading-kp", type=float, default=1.5)
parser.add_argument("--line-lateral-kp", type=float, default=2.0)
parser.add_argument("--left-wheel-sign", type=float, default=1.0)
parser.add_argument("--right-wheel-sign", type=float, default=1.0)
parser.add_argument(
    "--yaw-sign",
    type=float,
    default=1.0,
    help="Yaw-to-wheel convention. Use -1 when positive yaw needs the left wheel faster than the right.",
)
parser.add_argument("--arm-down-target", type=float, default=0.05, help="Fallback lowered arm target [rad].")
parser.add_argument("--arm-grasp-target", type=float, default=None, help="Fixed arm target for the cube-top grasp [rad].")
parser.add_argument("--arm-lift-target", type=float, default=ARM_MIDPOINT, help="Post-grasp lift target [rad].")
parser.add_argument("--rod-retract-target", type=float, default=0.0, help="Retracted rod target [m].")
parser.add_argument("--rod-grasp-target", type=float, default=None, help="Fixed grasp rod target [m].")
parser.add_argument(
    "--rod-cube-offset",
    type=float,
    default=0.08,
    help="Distance to leave between the cube face and rod target when auto-computing rod extension [m].",
)
parser.add_argument(
    "--grasp-height-over-cube",
    type=float,
    default=0.035,
    help="Desired gripper hover height above the cube top-center [m].",
)
parser.add_argument(
    "--gripper-forward-offset",
    type=float,
    default=None,
    help="Approximate forward offset from the rod extension coordinate to the gripper contact center [m].",
)
parser.add_argument(
    "--arm-height-gain",
    type=float,
    default=2.5,
    help="Closed-loop arm gain from gripper z error to arm_joint target.",
)
parser.add_argument("--rod-forward-gain", type=float, default=0.8, help="Closed-loop rod gain from gripper x error.")
parser.add_argument("--gripper-center-body-pattern", type=str, default=".*gripper.*|.*silicon.*")
parser.add_argument("--gripper-open-target", type=float, default=GRIPPER_LIMITS[0], help="Open gripper target [m].")
parser.add_argument("--gripper-close-target", type=float, default=GRIPPER_LIMITS[1], help="Closed gripper target [m].")
parser.add_argument("--gripper-success-tolerance", type=float, default=0.002)
parser.add_argument(
    "--gripper-grasp-min-closure",
    type=float,
    default=0.010,
    help="Minimum inward travel from the open limit for each gripper finger to count as a grasp [m].",
)
parser.add_argument("--print-gripper-limits", action="store_true", default=False)
parser.add_argument("--show-tracks", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--track-z", type=float, default=0.035, help="Height of track lines above the ground [m].")
parser.add_argument("--track-width", type=float, default=0.02, help="Visual track line width.")
parser.add_argument("--track-sample-distance", type=float, default=0.02, help="Actual trail sample spacing [m].")
parser.add_argument("--actual-track-max-points", type=int, default=400)
parser.add_argument("--track-ready-remaining-tolerance", type=float, default=0.03)
parser.add_argument("--track-ready-lateral-tolerance", type=float, default=0.03)
parser.add_argument("--track-ready-heading-tolerance", type=float, default=0.12)
parser.add_argument("--align-duration", type=float, default=0.8)
stop_after_align_group = parser.add_mutually_exclusive_group()
stop_after_align_group.add_argument(
    "--stop-after-align",
    dest="stop_after_align",
    action="store_true",
    help="Stop after the robot/gripper axis is aligned with the cube centerline at standoff.",
)
stop_after_align_group.add_argument(
    "--no-stop-after-align",
    dest="stop_after_align",
    action="store_false",
    help="Continue into the scripted arm/rod/gripper grasp after centerline alignment.",
)
parser.set_defaults(stop_after_align=False)
parser.add_argument("--lower-duration", type=float, default=1.5)
parser.add_argument("--extend-duration", type=float, default=1.5)
parser.add_argument("--close-duration", type=float, default=1.0)
parser.add_argument("--lift-duration", type=float, default=1.2)
parser.add_argument("--caster-swivel-stiffness", type=float, default=0.0)
parser.add_argument("--caster-swivel-damping", type=float, default=3.0)
parser.add_argument("--caster-swivel-effort", type=float, default=2.0)
parser.add_argument("--print-interval", type=float, default=0.5)
parser.add_argument("--list-joints", action="store_true", default=False)
parser.add_argument(
    "--keep-reset-terminations",
    action="store_true",
    default=False,
    help="Keep task terminations enabled. By default this sandbox disables them so the scene does not respawn.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if _stop_after_align_override is not None:
    args_cli.stop_after_align = _stop_after_align_override

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
from cheatcode_common import (
    MANIPULATOR_ACTION_SLICE,
    blank_actions,
    configure_caster_stabilizers,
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
    ALIGNED = "aligned_at_standoff"
    LOWER = "lower_arm_open_gripper"
    CLOSE = "close_gripper"
    LIFT = "lift_arm_closed_gripper"
    HOLD = "hold_lifted_grasp"


def _cube_relative_pose(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    robot = env.unwrapped.scene["robot"]
    cube = env.unwrapped.scene["cube"]
    rel_pos_w = cube.data.root_pos_w - robot.data.root_pos_w
    rel_pos_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), rel_pos_w)
    distance = torch.norm(rel_pos_b[:, :2], dim=1)
    heading_error = torch.atan2(rel_pos_b[:, 1], rel_pos_b[:, 0])
    return rel_pos_b, distance, heading_error


def _cube_top_center(env, args_cli) -> torch.Tensor:
    cube = env.unwrapped.scene["cube"]
    top_offset = torch.tensor(
        [0.0, 0.0, 0.5 * args_cli.cube_size],
        dtype=cube.data.root_pos_w.dtype,
        device=cube.data.root_pos_w.device,
    )
    return cube.data.root_pos_w + top_offset


def _desired_gripper_hover(env, args_cli) -> torch.Tensor:
    cube_top = _cube_top_center(env, args_cli)
    hover_offset = torch.tensor(
        [0.0, 0.0, args_cli.grasp_height_over_cube],
        dtype=cube_top.dtype,
        device=cube_top.device,
    )
    return cube_top + hover_offset


def _joint_position(env, joint_name: str) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    cache_name = f"{joint_name}_joint_id"
    if not hasattr(_joint_position, cache_name):
        joint_ids, _ = robot.find_joints(joint_name)
        if len(joint_ids) != 1:
            raise RuntimeError(f"Expected one joint named {joint_name}, found {len(joint_ids)}")
        setattr(_joint_position, cache_name, joint_ids[0])
    return robot.data.joint_pos[:, getattr(_joint_position, cache_name)]


def _gripper_center_position(env, args_cli) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    if not hasattr(_gripper_center_position, "body_ids"):
        body_ids, body_names = robot.find_bodies(args_cli.gripper_center_body_pattern)
        filtered = [
            (body_id, body_name)
            for body_id, body_name in zip(body_ids, body_names)
            if "wheel" not in body_name.lower() and "base" not in body_name.lower()
        ]
        if filtered:
            body_ids = [body_id for body_id, _ in filtered]
            body_names = [body_name for _, body_name in filtered]
        if not body_ids:
            raise RuntimeError(
                "Could not find gripper body coordinates. Run with --list-joints and inspect robot body names, "
                "then set --gripper-center-body-pattern."
            )
        _gripper_center_position.body_ids = body_ids
        _gripper_center_position.body_names = body_names
        print("Using gripper bodies for center estimate: " + ", ".join(body_names))

    return robot.data.body_pos_w[:, _gripper_center_position.body_ids, :].mean(dim=1)


def _gripper_to_cube_error_b(env, args_cli) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    desired_hover_w = _desired_gripper_hover(env, args_cli)
    gripper_center_w = _gripper_center_position(env, args_cli)
    error_w = desired_hover_w - gripper_center_w
    return quat_apply_inverse(yaw_quat(robot.data.root_quat_w), error_w)


def _live_grasp_targets(env, args_cli) -> tuple[float, float]:
    error_b = _gripper_to_cube_error_b(env, args_cli)
    current_arm = _joint_position(env, "arm_joint")[0].item()
    current_rod = _joint_position(env, "carbon_rod_joint")[0].item()

    if args_cli.rod_grasp_target is None:
        rod_target = current_rod + args_cli.rod_forward_gain * error_b[0, 0].item()
        rod_target = min(max(rod_target, ROD_LIMITS[0]), ROD_LIMITS[1])
    else:
        rod_target = min(max(args_cli.rod_grasp_target, ROD_LIMITS[0]), ROD_LIMITS[1])

    if args_cli.arm_grasp_target is None:
        arm_target = current_arm + args_cli.arm_height_gain * error_b[0, 2].item()
        arm_target = min(max(arm_target, ARM_LIMITS[0]), ARM_LIMITS[1])
    else:
        arm_target = min(max(args_cli.arm_grasp_target, ARM_LIMITS[0]), ARM_LIMITS[1])

    return arm_target, rod_target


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
    stop_offset = torch.full_like(length_to_cube, args_cli.stop_distance + 0.5 * args_cli.cube_size)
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


def _line_follow_command(env, args_cli) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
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
    return linear_speed, yaw_rate, error["cube_distance"], error["cube_heading_error"], error


def _track_ready_for_arm_descent(error: dict[str, torch.Tensor], args_cli) -> bool:
    return (
        torch.abs(error["remaining_distance"][0]) < args_cli.track_ready_remaining_tolerance
        and torch.abs(error["lateral_error"][0]) < args_cli.track_ready_lateral_tolerance
        and torch.abs(error["heading_error"][0]) < args_cli.track_ready_heading_tolerance
    )


def _grasp_ik_targets(env, args_cli) -> tuple[float, float]:
    """Approximate IK from cube top-center to the available arm and rod actions.

    This robot exposes only a coarse arm angle and a prismatic rod in the action
    space, so the target is intentionally heuristic: yaw aligns the base to the
    cube, the rod reaches the desired gripper hover x-position, and the arm angle
    is biased by the desired hover height.
    """
    if args_cli.rod_grasp_target is not None and args_cli.arm_grasp_target is not None:
        rod_target = min(max(args_cli.rod_grasp_target, ROD_LIMITS[0]), ROD_LIMITS[1])
        arm_target = min(max(args_cli.arm_grasp_target, ARM_LIMITS[0]), ARM_LIMITS[1])
        return arm_target, rod_target

    robot = env.unwrapped.scene["robot"]
    desired_hover_w = _desired_gripper_hover(env, args_cli)
    rel_hover_w = desired_hover_w - robot.data.root_pos_w
    rel_hover_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), rel_hover_w)

    if args_cli.rod_grasp_target is None:
        forward_offset = args_cli.gripper_forward_offset
        if forward_offset is None:
            forward_offset = args_cli.rod_cube_offset
        rod_target = rel_hover_b[0, 0].item() - forward_offset
        rod_target = min(max(rod_target, ROD_LIMITS[0]), ROD_LIMITS[1])
    else:
        rod_target = min(max(args_cli.rod_grasp_target, ROD_LIMITS[0]), ROD_LIMITS[1])

    if args_cli.arm_grasp_target is None:
        arm_target = args_cli.arm_down_target + args_cli.arm_height_gain * max(rel_hover_b[0, 2].item(), 0.0)
        arm_target = min(max(arm_target, ARM_LIMITS[0]), ARM_LIMITS[1])
    else:
        arm_target = min(max(args_cli.arm_grasp_target, ARM_LIMITS[0]), ARM_LIMITS[1])

    return arm_target, rod_target


def _cache_grasp_targets(env, args_cli) -> tuple[float, float]:
    if not hasattr(_cheatcode_actions, "rod_grasp_target"):
        arm_grasp_target, rod_grasp_target = _live_grasp_targets(env, args_cli)
        _cheatcode_actions.arm_grasp_target = arm_grasp_target
        _cheatcode_actions.rod_grasp_target = rod_grasp_target
    return _cheatcode_actions.arm_grasp_target, _cheatcode_actions.rod_grasp_target


class TrackVisualizer:
    """Draw the expected straight path in green and measured robot trail in red."""

    def __init__(self, env, args_cli):
        self._args = args_cli
        self._stage = sim_utils.get_current_stage()
        UsdGeom.Xform.Define(self._stage, "/World/Visuals")
        self._actual_points = []
        self._expected_curve = self._make_curve(
            "/World/Visuals/cheatcode_expected_track",
            color=(0.0, 0.9, 0.15),
        )
        self._actual_curve = self._make_curve(
            "/World/Visuals/cheatcode_actual_track",
            color=(1.0, 0.05, 0.02),
        )
        self._initialize_expected_track(env)
        self.update_actual_track(env, force=True)

    def _make_curve(self, prim_path: str, color: tuple[float, float, float]):
        curve = UsdGeom.BasisCurves.Define(self._stage, prim_path)
        curve.CreateTypeAttr("linear")
        curve.CreateWrapAttr("nonperiodic")
        curve.CreateWidthsAttr([])
        curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        curve.CreateCurveVertexCountsAttr([0])
        curve.CreatePointsAttr([])
        return curve

    def _initialize_expected_track(self, env) -> None:
        robot = env.unwrapped.scene["robot"]
        cube = env.unwrapped.scene["cube"]
        start = robot.data.root_pos_w[0, :2].detach().cpu()
        cube_xy = cube.data.root_pos_w[0, :2].detach().cpu()
        to_cube = cube_xy - start
        distance = torch.norm(to_cube).item()
        if distance > 1.0e-6:
            direction = to_cube / distance
            stop_offset = min(self._args.stop_distance + 0.5 * self._args.cube_size, 0.9 * distance)
            end = cube_xy - direction * stop_offset
        else:
            end = start + torch.tensor([1.0, 0.0]) * self._args.cube_x

        self._set_curve_points(self._expected_curve, [start, end])

    def update_actual_track(self, env, force: bool = False) -> None:
        robot = env.unwrapped.scene["robot"]
        pos_xy = robot.data.root_pos_w[0, :2].detach().cpu()
        if self._actual_points and not force:
            last = self._actual_points[-1]
            if torch.norm(pos_xy - last).item() < self._args.track_sample_distance:
                return

        self._actual_points.append(pos_xy)
        if len(self._actual_points) > self._args.actual_track_max_points:
            self._actual_points = self._actual_points[-self._args.actual_track_max_points :]
        self._set_curve_points(self._actual_curve, self._actual_points)

    def _set_curve_points(self, curve, xy_points: list[torch.Tensor]) -> None:
        display_points = xy_points
        if len(display_points) == 1:
            display_points = [display_points[0], display_points[0]]
        points = [Gf.Vec3f(float(point[0]), float(point[1]), self._args.track_z) for point in display_points]
        curve.GetCurveVertexCountsAttr().Set([len(points)])
        curve.GetPointsAttr().Set(points)
        curve.GetWidthsAttr().Set([self._args.track_width] * len(points))


def _drive_to_cube_command(env, args_cli) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, distance, heading_error = _cube_relative_pose(env)
    target_center_distance = args_cli.stop_distance + 0.5 * args_cli.cube_size
    distance_error = distance - target_center_distance

    linear_speed = torch.clamp(
        args_cli.distance_kp * distance_error,
        min=0.0,
        max=args_cli.max_forward_speed,
    )
    yaw_rate = torch.clamp(
        args_cli.heading_kp * heading_error,
        min=-args_cli.max_yaw_rate,
        max=args_cli.max_yaw_rate,
    )

    at_distance = torch.abs(distance_error) < args_cli.distance_tolerance
    at_heading = torch.abs(heading_error) < args_cli.heading_tolerance
    linear_speed = torch.where(at_distance, torch.zeros_like(linear_speed), linear_speed)
    yaw_rate = torch.where(at_distance & at_heading, torch.zeros_like(yaw_rate), yaw_rate)
    return linear_speed, yaw_rate, distance, heading_error


def _align_yaw_command(env, args_cli) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


def _zero_base_command(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, distance, heading_error = _cube_relative_pose(env)
    linear_speed = torch.zeros_like(distance)
    yaw_rate = torch.zeros_like(distance)
    return linear_speed, yaw_rate, distance, heading_error


def _wheel_speeds_from_base_command(linear_speed: torch.Tensor, yaw_rate: torch.Tensor, args_cli):
    wheel_yaw_rate = args_cli.yaw_sign * yaw_rate
    left_linear = linear_speed - 0.5 * args_cli.wheel_base * wheel_yaw_rate
    right_linear = linear_speed + 0.5 * args_cli.wheel_base * wheel_yaw_rate
    left_wheel = args_cli.left_wheel_sign * left_linear / args_cli.wheel_radius
    right_wheel = args_cli.right_wheel_sign * right_linear / args_cli.wheel_radius
    return left_wheel, right_wheel


def _phase_elapsed() -> float:
    return time.time() - _cheatcode_actions.phase_start_time


def _set_phase(phase: str) -> None:
    _cheatcode_actions.phase = phase
    _cheatcode_actions.phase_start_time = time.time()
    if phase == PickPhase.DRIVE and hasattr(_cheatcode_actions, "rod_grasp_target"):
        delattr(_cheatcode_actions, "rod_grasp_target")
    if phase == PickPhase.DRIVE and hasattr(_cheatcode_actions, "arm_grasp_target"):
        delattr(_cheatcode_actions, "arm_grasp_target")


def _phase_targets(env, args_cli, phase: str) -> tuple[float, float, float]:
    elapsed = _phase_elapsed()
    arm_down_target = ARM_LIMITS[0]
    rod_target = args_cli.rod_retract_target

    if phase in (PickPhase.DRIVE, PickPhase.ALIGN, PickPhase.ALIGNED):
        return ARM_MIDPOINT, args_cli.rod_retract_target, args_cli.gripper_open_target
    if phase == PickPhase.LOWER:
        arm_target = smooth_target(ARM_MIDPOINT, arm_down_target, elapsed, args_cli.lower_duration)
        return arm_target, rod_target, args_cli.gripper_open_target
    if phase == PickPhase.CLOSE:
        gripper_target = smooth_target(args_cli.gripper_open_target, args_cli.gripper_close_target, elapsed, args_cli.close_duration)
        return arm_down_target, rod_target, gripper_target
    if phase == PickPhase.LIFT:
        arm_target = smooth_target(arm_down_target, args_cli.arm_lift_target, elapsed, args_cli.lift_duration)
        return arm_target, rod_target, args_cli.gripper_close_target
    return args_cli.arm_lift_target, rod_target, args_cli.gripper_close_target


def _advance_phase_if_ready(
    env,
    args_cli,
    distance: torch.Tensor,
    heading_error: torch.Tensor,
    tracking_error: dict[str, torch.Tensor] | None,
) -> None:
    phase = _cheatcode_actions.phase
    elapsed = _phase_elapsed()
    target_center_distance = args_cli.stop_distance + 0.5 * args_cli.cube_size
    distance_error = torch.abs(distance[0] - target_center_distance)
    heading_abs = torch.abs(heading_error[0])

    if phase == PickPhase.DRIVE:
        if tracking_error is not None:
            at_standoff = tracking_error["remaining_distance"][0] < args_cli.distance_tolerance
        else:
            at_standoff = distance_error < args_cli.distance_tolerance
        if at_standoff:
            _set_phase(PickPhase.ALIGN)
    elif phase == PickPhase.ALIGN:
        track_error = _trajectory_tracking_error(env, args_cli)
        if (
            heading_abs < args_cli.heading_tolerance
            and _track_ready_for_arm_descent(track_error, args_cli)
            and elapsed >= args_cli.align_duration
        ):
            if args_cli.stop_after_align:
                _set_phase(PickPhase.ALIGNED)
            else:
                _set_phase(PickPhase.LOWER)
    elif phase == PickPhase.LOWER:
        arm_pos = _joint_position(env, "arm_joint")
        arm_at_lower_limit = torch.abs(arm_pos[0] - ARM_LIMITS[0]) < 0.02
        if arm_at_lower_limit or elapsed >= args_cli.lower_duration:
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
        linear_speed, yaw_rate, distance, heading_error, tracking_error = _line_follow_command(env, args_cli)
    elif phase == PickPhase.ALIGN:
        linear_speed, yaw_rate, distance, heading_error = _align_yaw_command(env, args_cli)
        tracking_error = _trajectory_tracking_error(env, args_cli)
    elif phase == PickPhase.ALIGNED:
        linear_speed, yaw_rate, distance, heading_error = _zero_base_command(env)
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
        arm_target, rod_target, gripper_target = _phase_targets(env, args_cli, phase)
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

    gripper_error_b = None

    _advance_phase_if_ready(env, args_cli, distance, heading_error, tracking_error)
    return (
        actions,
        phase,
        left_wheel,
        right_wheel,
        distance,
        heading_error,
        tracking_error,
        gripper_error_b,
        arm_target,
        rod_target,
        gripper_target,
    )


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


def _joint_limits(env, joint_name: str) -> tuple[float, float]:
    robot = env.unwrapped.scene["robot"]
    joint_ids, _ = robot.find_joints(joint_name)
    if len(joint_ids) != 1:
        raise RuntimeError(f"Expected one joint named {joint_name}, found {len(joint_ids)}")
    joint_id = joint_ids[0]
    limits = getattr(robot.data, "soft_joint_pos_limits", None)
    if limits is None:
        limits = getattr(robot.data, "joint_pos_limits", None)
    if limits is None:
        return GRIPPER_LIMITS
    return limits[0, joint_id].detach().cpu().tolist()


def _gripper_limits_from_sim(env) -> tuple[tuple[float, float], tuple[float, float]]:
    return _joint_limits(env, "silicon_gripper_left"), _joint_limits(env, "silicon_gripper_right")


def _gripper_closed_success(joints: dict[str, torch.Tensor], args_cli) -> bool:
    left_open = args_cli.gripper_open_target
    right_open = args_cli.gripper_open_target
    if hasattr(_gripper_closed_success, "sim_limits"):
        left_limits, right_limits = _gripper_closed_success.sim_limits
        left_open = left_limits[0]
        right_open = right_limits[0]
    left_travel = joints["silicon_gripper_left"][0].item() - left_open
    right_travel = joints["silicon_gripper_right"][0].item() - right_open
    left_grasped = left_travel >= args_cli.gripper_grasp_min_closure - args_cli.gripper_success_tolerance
    right_grasped = right_travel >= args_cli.gripper_grasp_min_closure - args_cli.gripper_success_tolerance
    return left_grasped and right_grasped


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    del agent_cfg
    env_cfg.scene.num_envs = args_cli.num_envs
    disable_demo_resets(env_cfg, args_cli.keep_reset_terminations)
    configure_caster_stabilizers(
        env_cfg,
        args_cli.caster_swivel_stiffness,
        args_cli.caster_swivel_damping,
        args_cli.caster_swivel_effort,
    )
    configure_fixed_cube_spawn(env_cfg, args_cli.cube_x, args_cli.cube_y)

    env = gym.make(args_cli.task, cfg=env_cfg)
    obs = env.reset()
    del obs
    gripper_limits = _gripper_limits_from_sim(env)
    _gripper_closed_success.sim_limits = gripper_limits
    track_visualizer = TrackVisualizer(env, args_cli) if args_cli.show_tracks else None

    print(
        "pick-cube cheatcode ready: "
        f"action_dim={env.unwrapped.action_manager.total_action_dim}, "
        f"cube=({args_cli.cube_x}, {args_cli.cube_y}), "
        f"stop_distance={args_cli.stop_distance}, "
        f"arm_down={args_cli.arm_down_target}, "
        f"arm_grasp={args_cli.arm_grasp_target if args_cli.arm_grasp_target is not None else 'auto'}, "
        f"rod_grasp={args_cli.rod_grasp_target if args_cli.rod_grasp_target is not None else 'auto'}"
    )
    if args_cli.print_gripper_limits:
        left_limits, right_limits = gripper_limits
        print(
            "sim gripper limits: "
            f"left=({left_limits[0]: .4f}, {left_limits[1]: .4f}), "
            f"right=({right_limits[0]: .4f}, {right_limits[1]: .4f}), "
            f"command_open={args_cli.gripper_open_target: .4f}, "
            f"command_close={args_cli.gripper_close_target: .4f}"
        )
    if args_cli.list_joints:
        print_joint_names(env)

    dt = env.unwrapped.step_dt
    last_print_time = 0.0

    while simulation_app.is_running():
        start_time = time.time()
        (
            actions,
            phase,
            left_wheel,
            right_wheel,
            distance,
            heading_error,
            tracking_error,
            gripper_error_b,
            arm_target,
            rod_target,
            gripper_target,
        ) = _cheatcode_actions(env, args_cli)

        if args_cli.print_interval > 0.0 and start_time - last_print_time >= args_cli.print_interval:
            robot = env.unwrapped.scene["robot"]
            pos = robot.data.root_pos_w[0]
            joints = _joint_positions(env)
            message = (
                "pick-cube cheatcode: "
                f"phase={phase}, "
                f"left={left_wheel[0].item(): .3f} rad/s, "
                f"right={right_wheel[0].item(): .3f} rad/s, "
                f"dist={distance[0].item(): .3f} m, "
                f"heading={heading_error[0].item(): .3f} rad, "
                f"robot_xy=({pos[0].item(): .3f}, {pos[1].item(): .3f}), "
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
            if gripper_error_b is not None:
                message += (
                    f", gripper_err_b=({gripper_error_b[0, 0].item(): .3f}, "
                    f"{gripper_error_b[0, 1].item(): .3f}, "
                    f"{gripper_error_b[0, 2].item(): .3f})"
                )
            print(message)
            last_print_time = start_time

        env.step(actions)
        if track_visualizer is not None:
            track_visualizer.update_actual_track(env)

        if args_cli.real_time:
            sleep_time = dt - (time.time() - start_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
