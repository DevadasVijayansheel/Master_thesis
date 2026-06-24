#!/usr/bin/env python3

"""Direct-control sandbox for the social robot differential drive."""

import argparse
import sys
import time

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Cheat-code controller for social robot differential-drive tuning.")
parser.add_argument("--task", type=str, default="SocialRobot-Cube-GroundTruth-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument(
    "--mode",
    choices=[
        "hold",
        "forward",
        "reverse",
        "spin-left",
        "spin-right",
        "circle-left",
        "circle-right",
        "line-follow",
        "drive-to-cube",
    ],
    default="drive-to-cube",
)
parser.add_argument("--cube-x", type=float, default=0.8, help="Fixed cube x position [m].")
parser.add_argument("--cube-y", type=float, default=0.0, help="Fixed cube y position [m].")
parser.add_argument("--cube-size", type=float, default=0.05, help="Cube edge length [m].")
parser.add_argument("--stop-distance", type=float, default=0.35, help="Stop distance from cube face [m].")
parser.add_argument("--distance-tolerance", type=float, default=0.02)
parser.add_argument("--heading-tolerance", type=float, default=0.08)
parser.add_argument("--wheel-radius", type=float, default=0.05)
parser.add_argument("--wheel-base", type=float, default=0.27, help="Distance between drive wheels [m].")
parser.add_argument("--drive-scale", type=float, default=10.0, help="Action scale used by JointVelocityActionCfg.")
parser.add_argument("--command-speed", type=float, default=0.25, help="Manual forward/reverse speed [m/s].")
parser.add_argument("--command-yaw-rate", type=float, default=0.8, help="Manual spin yaw rate [rad/s].")
parser.add_argument("--max-forward-speed", type=float, default=0.45)
parser.add_argument("--max-yaw-rate", type=float, default=1.2)
parser.add_argument("--distance-kp", type=float, default=0.8)
parser.add_argument("--heading-kp", type=float, default=1.8)
parser.add_argument("--line-heading-kp", type=float, default=1.5)
parser.add_argument("--line-lateral-kp", type=float, default=2.0)
parser.add_argument("--track-lateral-reward-weight", type=float, default=4.0)
parser.add_argument("--track-heading-reward-weight", type=float, default=1.0)
parser.add_argument("--left-wheel-sign", type=float, default=1.0)
parser.add_argument("--right-wheel-sign", type=float, default=1.0)
parser.add_argument(
    "--yaw-sign",
    type=float,
    default=1.0,
    help="Yaw-to-wheel convention. Use -1 when positive yaw needs the left wheel faster than the right.",
)
parser.add_argument("--caster-swivel-stiffness", type=float, default=0.0)
parser.add_argument("--caster-swivel-damping", type=float, default=3.0)
parser.add_argument("--caster-swivel-effort", type=float, default=2.0)
parser.add_argument("--show-tracks", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--track-z", type=float, default=0.035, help="Height of track lines above the ground [m].")
parser.add_argument("--track-width", type=float, default=0.02, help="Visual track line width.")
parser.add_argument("--track-sample-distance", type=float, default=0.02, help="Actual trail sample spacing [m].")
parser.add_argument("--actual-track-max-points", type=int, default=400)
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

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
from cheatcode_common import (
    blank_actions,
    configure_caster_stabilizers,
    configure_fixed_cube_spawn,
    disable_demo_resets,
    disable_manipulator_actions,
    print_joint_names,
    register_social_robot_tasks,
)
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, wrap_to_pi, yaw_quat
from isaaclab_tasks.utils.hydra import hydra_task_config


register_social_robot_tasks()

DRIVE_ACTION_SLICE = slice(0, 2)
MANIPULATOR_JOINT_NAMES = [
    "arm_joint",
    "carbon_rod_joint",
    "silicon_gripper_left",
    "silicon_gripper_right",
]
MANIPULATOR_HOLD_POSITIONS = [0.3925, 0.0, -0.015, -0.015]


class TrackVisualizer:
    """Draw the expected straight track and the measured robot trail."""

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


def _cube_relative_pose(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    robot = env.unwrapped.scene["robot"]
    cube = env.unwrapped.scene["cube"]
    rel_pos_w = cube.data.root_pos_w - robot.data.root_pos_w
    rel_pos_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), rel_pos_w)
    distance = torch.norm(rel_pos_b[:, :2], dim=1)
    heading_error = torch.atan2(rel_pos_b[:, 1], rel_pos_b[:, 0])
    return rel_pos_b, distance, heading_error


def _expected_track_geometry(env, args_cli) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cube = env.unwrapped.scene["cube"]
    device = env.unwrapped.device
    start = torch.zeros(env.unwrapped.num_envs, 2, device=device)
    cube_xy = cube.data.root_pos_w[:, :2]
    to_cube = cube_xy - start
    length_to_cube = torch.norm(to_cube, dim=1).clamp_min(1.0e-6)
    direction = to_cube / length_to_cube.unsqueeze(-1)
    stop_offset = torch.full_like(length_to_cube, args_cli.stop_distance + 0.5 * args_cli.cube_size)
    stop_offset = torch.minimum(stop_offset, 0.9 * length_to_cube)
    end = cube_xy - direction * stop_offset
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


def _trajectory_tracking_reward(error: dict[str, torch.Tensor], args_cli) -> torch.Tensor:
    lateral_cost = args_cli.track_lateral_reward_weight * torch.square(error["lateral_error"])
    heading_cost = args_cli.track_heading_reward_weight * torch.square(error["heading_error"])
    return torch.exp(-(lateral_cost + heading_cost))


def _line_follow_command(env, args_cli):
    error = _trajectory_tracking_error(env, args_cli)
    linear_speed = torch.full_like(error["cube_distance"], args_cli.command_speed)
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
    reward = _trajectory_tracking_reward(error, args_cli)
    return linear_speed, yaw_rate, error["cube_distance"], error["cube_heading_error"], error, reward


def _manual_base_command(env, args_cli) -> tuple[torch.Tensor, torch.Tensor]:
    linear_speed = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    yaw_rate = torch.zeros_like(linear_speed)

    if args_cli.mode == "forward":
        linear_speed[:] = args_cli.command_speed
    elif args_cli.mode == "reverse":
        linear_speed[:] = -args_cli.command_speed
    elif args_cli.mode == "spin-left":
        yaw_rate[:] = args_cli.command_yaw_rate
    elif args_cli.mode == "spin-right":
        yaw_rate[:] = -args_cli.command_yaw_rate
    elif args_cli.mode == "circle-left":
        linear_speed[:] = args_cli.command_speed
        yaw_rate[:] = args_cli.command_yaw_rate
    elif args_cli.mode == "circle-right":
        linear_speed[:] = args_cli.command_speed
        yaw_rate[:] = -args_cli.command_yaw_rate

    return linear_speed, yaw_rate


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


def _wheel_speeds_from_base_command(linear_speed: torch.Tensor, yaw_rate: torch.Tensor, args_cli):
    wheel_yaw_rate = args_cli.yaw_sign * yaw_rate
    left_linear = linear_speed - 0.5 * args_cli.wheel_base * wheel_yaw_rate
    right_linear = linear_speed + 0.5 * args_cli.wheel_base * wheel_yaw_rate
    left_wheel = args_cli.left_wheel_sign * left_linear / args_cli.wheel_radius
    right_wheel = args_cli.right_wheel_sign * right_linear / args_cli.wheel_radius
    return left_wheel, right_wheel


def _hold_manipulator_joints(env) -> None:
    robot = env.unwrapped.scene["robot"]
    if not hasattr(_hold_manipulator_joints, "joint_ids"):
        joint_ids = []
        for joint_name in MANIPULATOR_JOINT_NAMES:
            ids, _ = robot.find_joints(joint_name)
            if len(ids) != 1:
                raise RuntimeError(f"Expected one joint named {joint_name}, found {len(ids)}")
            joint_ids.append(ids[0])
        _hold_manipulator_joints.joint_ids = joint_ids
        _hold_manipulator_joints.joint_pos = torch.tensor(
            MANIPULATOR_HOLD_POSITIONS,
            dtype=torch.float32,
            device=env.unwrapped.device,
        ).repeat(env.unwrapped.num_envs, 1)

    robot.set_joint_position_target(
        _hold_manipulator_joints.joint_pos,
        joint_ids=_hold_manipulator_joints.joint_ids,
    )


def _cheatcode_actions(env, args_cli):
    actions = blank_actions(env)
    tracking_error = None
    tracking_reward = None

    if args_cli.mode == "drive-to-cube":
        linear_speed, yaw_rate, distance, heading_error = _drive_to_cube_command(env, args_cli)
    elif args_cli.mode == "line-follow":
        linear_speed, yaw_rate, distance, heading_error, tracking_error, tracking_reward = _line_follow_command(
            env,
            args_cli,
        )
    else:
        linear_speed, yaw_rate = _manual_base_command(env, args_cli)
        _, distance, heading_error = _cube_relative_pose(env)

    left_wheel, right_wheel = _wheel_speeds_from_base_command(linear_speed, yaw_rate, args_cli)
    actions[:, DRIVE_ACTION_SLICE] = torch.stack(
        (
            torch.clamp(left_wheel / args_cli.drive_scale, -1.0, 1.0),
            torch.clamp(right_wheel / args_cli.drive_scale, -1.0, 1.0),
        ),
        dim=1,
    )
    return actions, left_wheel, right_wheel, distance, heading_error, tracking_error, tracking_reward


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    del agent_cfg
    env_cfg.scene.num_envs = args_cli.num_envs
    disable_demo_resets(env_cfg, args_cli.keep_reset_terminations)
    disable_manipulator_actions(env_cfg)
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
    _hold_manipulator_joints(env)
    track_visualizer = TrackVisualizer(env, args_cli) if args_cli.show_tracks else None

    print(
        "diff-drive cheatcode ready: "
        f"mode={args_cli.mode}, action_dim={env.unwrapped.action_manager.total_action_dim}, "
        f"left_sign={args_cli.left_wheel_sign}, right_sign={args_cli.right_wheel_sign}, "
        f"yaw_sign={args_cli.yaw_sign}, "
        f"caster_kd=({args_cli.caster_swivel_stiffness}, {args_cli.caster_swivel_damping})"
    )
    if args_cli.list_joints:
        print_joint_names(env)

    dt = env.unwrapped.step_dt
    last_print_time = 0.0

    while simulation_app.is_running():
        start_time = time.time()
        actions, left_wheel, right_wheel, distance, heading_error, tracking_error, tracking_reward = (
            _cheatcode_actions(env, args_cli)
        )

        if args_cli.print_interval > 0.0 and start_time - last_print_time >= args_cli.print_interval:
            robot = env.unwrapped.scene["robot"]
            pos = robot.data.root_pos_w[0]
            message = (
                "diff-drive cheatcode: "
                f"left={left_wheel[0].item(): .3f} rad/s, "
                f"right={right_wheel[0].item(): .3f} rad/s, "
                f"dist={distance[0].item(): .3f} m, "
                f"heading={heading_error[0].item(): .3f} rad, "
                f"robot_xy=({pos[0].item(): .3f}, {pos[1].item(): .3f})"
            )
            if tracking_error is not None and tracking_reward is not None:
                message += (
                    f", lateral_error={tracking_error['lateral_error'][0].item(): .3f} m, "
                    f"track_heading_error={tracking_error['heading_error'][0].item(): .3f} rad, "
                    f"track_reward={tracking_reward[0].item(): .3f}"
                )
            print(message)
            last_print_time = start_time

        _hold_manipulator_joints(env)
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
