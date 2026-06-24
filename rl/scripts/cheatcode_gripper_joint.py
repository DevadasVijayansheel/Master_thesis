#!/usr/bin/env python3

"""Direct-control sandbox for the social robot silicon gripper joints."""

import argparse
import math
import sys
import time

from isaaclab.app import AppLauncher


ARM_LIMITS = (0.0, 0.785)
ARM_MIDPOINT = 0.5 * (ARM_LIMITS[0] + ARM_LIMITS[1])
ROD_LIMITS = (0.0, 0.5)
ROD_MIDPOINT = 0.5 * (ROD_LIMITS[0] + ROD_LIMITS[1])
GRIPPER_LIMITS = (-0.015, 0.012)
GRIPPER_MIDPOINT = 0.5 * (GRIPPER_LIMITS[0] + GRIPPER_LIMITS[1])

parser = argparse.ArgumentParser(description="Cheat-code controller for silicon gripper tuning.")
parser.add_argument("--task", type=str, default="SocialRobot-Cube-GroundTruth-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument(
    "--mode",
    choices=["gripper-hold", "gripper-open", "gripper-close", "gripper-cycle", "gripper-oscillate"],
    default="gripper-cycle",
)
parser.add_argument("--print-interval", type=float, default=0.5)
parser.add_argument("--list-joints", action="store_true", default=False)
parser.add_argument("--auto-gripper-test", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--gripper-action", type=float, default=-1.0, help="Normalized gripper action if auto testing is disabled.")
parser.add_argument("--gripper-open-target", type=float, default=GRIPPER_LIMITS[0], help="Open gripper target [m].")
parser.add_argument("--gripper-mid-target", type=float, default=GRIPPER_MIDPOINT, help="Mid gripper target [m].")
parser.add_argument("--gripper-close-target", type=float, default=GRIPPER_LIMITS[1], help="Closed gripper target [m].")
parser.add_argument("--gripper-rest-duration", type=float, default=1.0, help="Seconds to hold the gripper open before cycling.")
parser.add_argument("--gripper-phase-duration", type=float, default=2.0, help="Seconds for each gripper movement phase.")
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

from cheatcode_common import (
    MANIPULATOR_ACTION_SLICE,
    blank_actions,
    disable_demo_resets,
    normalized_joint_action,
    print_joint_names,
    register_social_robot_tasks,
    smooth_target,
)
from isaaclab_tasks.utils.hydra import hydra_task_config


register_social_robot_tasks()


def _gripper_test_actions(args_cli) -> tuple[float, float, float, str, float]:
    arm_action = normalized_joint_action(ARM_MIDPOINT, ARM_LIMITS)
    rod_action = normalized_joint_action(ROD_MIDPOINT, ROD_LIMITS)
    if not args_cli.auto_gripper_test:
        return arm_action, rod_action, args_cli.gripper_action, "manual", float("nan")

    if not hasattr(_gripper_test_actions, "start_time"):
        _gripper_test_actions.start_time = time.time()

    if args_cli.mode == "gripper-hold":
        gripper_target = args_cli.gripper_mid_target
        phase = "gripper_midpoint"
    elif args_cli.mode == "gripper-open":
        gripper_target = args_cli.gripper_open_target
        phase = "gripper_open"
    elif args_cli.mode == "gripper-close":
        gripper_target = args_cli.gripper_close_target
        phase = "gripper_closed"
    elif args_cli.mode == "gripper-cycle":
        phase_duration = max(args_cli.gripper_phase_duration, 1.0e-3)
        elapsed = time.time() - _gripper_test_actions.start_time
        if elapsed < args_cli.gripper_rest_duration:
            gripper_target = args_cli.gripper_open_target
            phase = "gripper_open_rest"
        else:
            cycle_elapsed = elapsed - args_cli.gripper_rest_duration
            phase_index = int(cycle_elapsed / phase_duration) % 4
            phase_elapsed = cycle_elapsed % phase_duration
            if phase_index in (0, 2):
                gripper_target = smooth_target(
                    args_cli.gripper_open_target,
                    args_cli.gripper_close_target,
                    phase_elapsed,
                    phase_duration,
                )
                phase = "move_to_closed"
            else:
                gripper_target = smooth_target(
                    args_cli.gripper_close_target,
                    args_cli.gripper_open_target,
                    phase_elapsed,
                    phase_duration,
                )
                phase = "move_to_open"
    else:
        half_period = max(args_cli.gripper_phase_duration, 1.0e-3)
        elapsed = time.time() - _gripper_test_actions.start_time
        if elapsed < args_cli.gripper_rest_duration:
            gripper_target = args_cli.gripper_open_target
            phase = "gripper_open_rest"
        else:
            elapsed -= args_cli.gripper_rest_duration
            amplitude = 0.5 * (args_cli.gripper_close_target - args_cli.gripper_open_target)
            gripper_target = args_cli.gripper_mid_target + amplitude * math.sin(0.5 * math.pi * elapsed / half_period)
            phase = "oscillate_close" if gripper_target >= args_cli.gripper_mid_target else "oscillate_open"

    return arm_action, rod_action, normalized_joint_action(gripper_target, GRIPPER_LIMITS), phase, gripper_target


def _cheatcode_actions(env, args_cli) -> tuple[torch.Tensor, str, float]:
    actions = blank_actions(env)
    if actions.shape[1] < MANIPULATOR_ACTION_SLICE.stop:
        return actions, "disabled", float("nan")

    arm_action, rod_action, gripper_action, phase, gripper_target = _gripper_test_actions(args_cli)
    actions[:, MANIPULATOR_ACTION_SLICE] = torch.tensor(
        [arm_action, rod_action, gripper_action],
        dtype=actions.dtype,
        device=actions.device,
    )
    return actions, phase, gripper_target


def _gripper_joint_positions(env) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    if not hasattr(_gripper_joint_positions, "joint_ids"):
        joint_ids = []
        for joint_name in ("silicon_gripper_left", "silicon_gripper_right"):
            ids, _ = robot.find_joints(joint_name)
            if len(ids) != 1:
                raise RuntimeError(f"Expected one joint named {joint_name}, found {len(ids)}")
            joint_ids.append(ids[0])
        _gripper_joint_positions.joint_ids = joint_ids
    return robot.data.joint_pos[:, _gripper_joint_positions.joint_ids]


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    del agent_cfg
    env_cfg.scene.num_envs = args_cli.num_envs
    disable_demo_resets(env_cfg, args_cli.keep_reset_terminations)

    env = gym.make(args_cli.task, cfg=env_cfg)
    obs = env.reset()
    del obs

    print(
        "gripper-only cheatcode ready: "
        f"mode={args_cli.mode}, action_dim={env.unwrapped.action_manager.total_action_dim}, "
        f"gripper_limits={GRIPPER_LIMITS}, gripper_open={args_cli.gripper_open_target}, "
        f"gripper_mid={args_cli.gripper_mid_target}, gripper_close={args_cli.gripper_close_target}"
    )
    if args_cli.list_joints:
        print_joint_names(env)

    dt = env.unwrapped.step_dt
    last_print_time = 0.0

    while simulation_app.is_running():
        start_time = time.time()
        actions, gripper_phase, gripper_target = _cheatcode_actions(env, args_cli)

        if args_cli.print_interval > 0.0 and start_time - last_print_time >= args_cli.print_interval:
            gripper_pos = _gripper_joint_positions(env)
            print(
                "gripper-only cheatcode: "
                f"gripper_phase={gripper_phase}, "
                f"gripper_target={gripper_target: .4f} m, "
                f"left_pos={gripper_pos[0, 0].item(): .4f} m, "
                f"right_pos={gripper_pos[0, 1].item(): .4f} m"
            )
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
