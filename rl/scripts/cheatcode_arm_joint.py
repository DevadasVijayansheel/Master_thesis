#!/usr/bin/env python3

"""Direct-control sandbox for the social robot arm joint."""

import argparse
import math
import sys
import time

from isaaclab.app import AppLauncher


ARM_LIMITS = (0.0, 0.785)
ARM_MIDPOINT = 0.5 * (ARM_LIMITS[0] + ARM_LIMITS[1])
ROD_LIMITS = (0.0, 0.5)
GRIPPER_LIMITS = (-0.015, 0.012)

parser = argparse.ArgumentParser(description="Cheat-code controller for arm_joint tuning.")
parser.add_argument("--task", type=str, default="SocialRobot-Cube-GroundTruth-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument(
    "--mode",
    choices=["arm-hold", "arm-down", "arm-midpoint", "arm-cycle", "arm-swing", "arm-oscillate"],
    default="arm-swing",
)
parser.add_argument("--print-interval", type=float, default=0.5)
parser.add_argument("--list-joints", action="store_true", default=False)
parser.add_argument("--auto-arm-test", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--arm-action", type=float, default=0.0, help="Normalized arm action if auto testing is disabled.")
parser.add_argument("--arm-down-target", type=float, default=ARM_LIMITS[0], help="Arm down target [rad].")
parser.add_argument("--arm-mid-target", type=float, default=ARM_MIDPOINT, help="Arm rest/midpoint target [rad].")
parser.add_argument("--arm-up-target", type=float, default=ARM_LIMITS[1], help="Arm up target [rad].")
parser.add_argument("--rod-target", type=float, default=0.0, help="Rod target [m] while testing the arm.")
parser.add_argument("--gripper-target", type=float, default=-0.015, help="Gripper target [m] while testing the arm.")
parser.add_argument("--arm-rest-duration", type=float, default=1.0, help="Seconds to hold midpoint before swinging.")
parser.add_argument("--arm-phase-duration", type=float, default=3.0, help="Seconds for each arm phase.")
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


def _arm_test_actions(args_cli) -> tuple[float, float, float, str, float]:
    rod_action = normalized_joint_action(args_cli.rod_target, ROD_LIMITS)
    gripper_action = normalized_joint_action(args_cli.gripper_target, GRIPPER_LIMITS)
    if not args_cli.auto_arm_test:
        return args_cli.arm_action, rod_action, gripper_action, "manual", float("nan")

    if not hasattr(_arm_test_actions, "start_time"):
        _arm_test_actions.start_time = time.time()

    if args_cli.mode in ("arm-hold", "arm-midpoint"):
        arm_target = args_cli.arm_mid_target
        phase = "arm_midpoint"
    elif args_cli.mode == "arm-down":
        arm_target = args_cli.arm_down_target
        phase = "arm_down"
    elif args_cli.mode == "arm-cycle":
        phase_duration = max(args_cli.arm_phase_duration, 1.0e-3)
        elapsed = time.time() - _arm_test_actions.start_time
        phase_index = int(elapsed / phase_duration) % 2
        phase_elapsed = elapsed % phase_duration
        if phase_index == 0:
            arm_target = smooth_target(args_cli.arm_down_target, args_cli.arm_up_target, phase_elapsed, phase_duration)
            phase = "swing_up"
        else:
            arm_target = smooth_target(args_cli.arm_up_target, args_cli.arm_down_target, phase_elapsed, phase_duration)
            phase = "swing_down"
    elif args_cli.mode == "arm-swing":
        phase_duration = max(args_cli.arm_phase_duration, 1.0e-3)
        elapsed = time.time() - _arm_test_actions.start_time
        if elapsed < args_cli.arm_rest_duration:
            arm_target = args_cli.arm_mid_target
            phase = "arm_midpoint_rest"
        else:
            swing_elapsed = elapsed - args_cli.arm_rest_duration
            phase_index = int(swing_elapsed / phase_duration) % 4
            phase_elapsed = swing_elapsed % phase_duration
            if phase_index == 0:
                arm_target = smooth_target(args_cli.arm_mid_target, args_cli.arm_down_target, phase_elapsed, phase_duration)
                phase = "move_to_lower_limit"
            elif phase_index == 1:
                arm_target = smooth_target(args_cli.arm_down_target, args_cli.arm_mid_target, phase_elapsed, phase_duration)
                phase = "move_to_midpoint"
            elif phase_index == 2:
                arm_target = smooth_target(args_cli.arm_mid_target, args_cli.arm_up_target, phase_elapsed, phase_duration)
                phase = "move_to_upper_limit"
            else:
                arm_target = smooth_target(args_cli.arm_up_target, args_cli.arm_mid_target, phase_elapsed, phase_duration)
                phase = "move_to_midpoint"
    else:
        half_period = max(args_cli.arm_phase_duration, 1.0e-3)
        elapsed = time.time() - _arm_test_actions.start_time
        if elapsed < args_cli.arm_rest_duration:
            arm_target = args_cli.arm_mid_target
            phase = "arm_midpoint_rest"
        else:
            elapsed -= args_cli.arm_rest_duration
            amplitude = 0.5 * (args_cli.arm_up_target - args_cli.arm_down_target)
            arm_target = args_cli.arm_mid_target + amplitude * math.sin(0.5 * math.pi * elapsed / half_period)
            phase = "oscillate_up" if arm_target >= args_cli.arm_mid_target else "oscillate_down"

    return normalized_joint_action(arm_target, ARM_LIMITS), rod_action, gripper_action, phase, arm_target


def _cheatcode_actions(env, args_cli) -> tuple[torch.Tensor, str, float]:
    actions = blank_actions(env)
    if actions.shape[1] < MANIPULATOR_ACTION_SLICE.stop:
        return actions, "disabled", float("nan")

    arm_action, rod_action, gripper_action, phase, arm_target = _arm_test_actions(args_cli)
    actions[:, MANIPULATOR_ACTION_SLICE] = torch.tensor(
        [arm_action, rod_action, gripper_action],
        dtype=actions.dtype,
        device=actions.device,
    )
    return actions, phase, arm_target


def _arm_joint_position(env) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    if not hasattr(_arm_joint_position, "joint_id"):
        joint_ids, _ = robot.find_joints("arm_joint")
        if len(joint_ids) != 1:
            raise RuntimeError(f"Expected one joint named arm_joint, found {len(joint_ids)}")
        _arm_joint_position.joint_id = joint_ids[0]
    return robot.data.joint_pos[:, _arm_joint_position.joint_id]


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    del agent_cfg
    env_cfg.scene.num_envs = args_cli.num_envs
    disable_demo_resets(env_cfg, args_cli.keep_reset_terminations)

    env = gym.make(args_cli.task, cfg=env_cfg)
    obs = env.reset()
    del obs

    print(
        "arm-only cheatcode ready: "
        f"mode={args_cli.mode}, action_dim={env.unwrapped.action_manager.total_action_dim}, "
        f"arm_limits={ARM_LIMITS}, arm_down={args_cli.arm_down_target}, "
        f"arm_mid={args_cli.arm_mid_target}, arm_up={args_cli.arm_up_target}"
    )
    if args_cli.list_joints:
        print_joint_names(env)

    dt = env.unwrapped.step_dt
    last_print_time = 0.0

    while simulation_app.is_running():
        start_time = time.time()
        actions, arm_phase, arm_target = _cheatcode_actions(env, args_cli)

        if args_cli.print_interval > 0.0 and start_time - last_print_time >= args_cli.print_interval:
            arm_pos = _arm_joint_position(env)
            print(
                "arm-only cheatcode: "
                f"arm_phase={arm_phase}, "
                f"arm_target={arm_target: .4f} rad, "
                f"arm_pos={arm_pos[0].item(): .4f} rad"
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
