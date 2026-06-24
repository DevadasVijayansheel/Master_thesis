#!/usr/bin/env python3

"""Direct-control sandbox for the social robot carbon rod joint."""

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

parser = argparse.ArgumentParser(description="Cheat-code controller for carbon_rod_joint tuning.")
parser.add_argument("--task", type=str, default="SocialRobot-Cube-GroundTruth-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument(
    "--mode",
    choices=["rod-hold", "rod-retract", "rod-extend", "rod-cycle", "rod-oscillate"],
    default="rod-cycle",
)
parser.add_argument("--print-interval", type=float, default=0.5)
parser.add_argument("--list-joints", action="store_true", default=False)
parser.add_argument("--auto-rod-test", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--rod-action", type=float, default=0.0, help="Normalized rod action if auto testing is disabled.")
parser.add_argument("--rod-retract-target", type=float, default=ROD_LIMITS[0], help="Rod retracted target [m].")
parser.add_argument("--rod-mid-target", type=float, default=ROD_MIDPOINT, help="Rod midpoint target [m].")
parser.add_argument("--rod-extend-target", type=float, default=ROD_LIMITS[1], help="Rod extended target [m].")
parser.add_argument("--gripper-target", type=float, default=-0.015, help="Fixed gripper joint target [m].")
parser.add_argument("--rod-rest-duration", type=float, default=1.0, help="Seconds to hold the rod at midpoint before cycling.")
parser.add_argument("--rod-phase-duration", type=float, default=3.0, help="Seconds for each rod movement phase.")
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


def _rod_test_actions(args_cli) -> tuple[float, float, float, str, float]:
    arm_action = normalized_joint_action(ARM_MIDPOINT, ARM_LIMITS)
    gripper_action = normalized_joint_action(args_cli.gripper_target, GRIPPER_LIMITS)
    if not args_cli.auto_rod_test:
        return arm_action, args_cli.rod_action, gripper_action, "manual", float("nan")

    if not hasattr(_rod_test_actions, "start_time"):
        _rod_test_actions.start_time = time.time()

    if args_cli.mode == "rod-hold":
        rod_target = args_cli.rod_mid_target
        phase = "rod_midpoint"
    elif args_cli.mode == "rod-retract":
        rod_target = args_cli.rod_retract_target
        phase = "rod_retracted"
    elif args_cli.mode == "rod-extend":
        rod_target = args_cli.rod_extend_target
        phase = "rod_extended"
    elif args_cli.mode == "rod-cycle":
        phase_duration = max(args_cli.rod_phase_duration, 1.0e-3)
        elapsed = time.time() - _rod_test_actions.start_time
        if elapsed < args_cli.rod_rest_duration:
            rod_target = args_cli.rod_mid_target
            phase = "rod_midpoint_rest"
        else:
            cycle_elapsed = elapsed - args_cli.rod_rest_duration
            phase_index = int(cycle_elapsed / phase_duration) % 4
            phase_elapsed = cycle_elapsed % phase_duration
            if phase_index == 0:
                rod_target = smooth_target(args_cli.rod_mid_target, args_cli.rod_retract_target, phase_elapsed, phase_duration)
                phase = "move_to_retracted"
            elif phase_index == 1:
                rod_target = smooth_target(args_cli.rod_retract_target, args_cli.rod_mid_target, phase_elapsed, phase_duration)
                phase = "move_to_midpoint"
            elif phase_index == 2:
                rod_target = smooth_target(args_cli.rod_mid_target, args_cli.rod_extend_target, phase_elapsed, phase_duration)
                phase = "move_to_extended"
            else:
                rod_target = smooth_target(args_cli.rod_extend_target, args_cli.rod_mid_target, phase_elapsed, phase_duration)
                phase = "move_to_midpoint"
    else:
        half_period = max(args_cli.rod_phase_duration, 1.0e-3)
        elapsed = time.time() - _rod_test_actions.start_time
        if elapsed < args_cli.rod_rest_duration:
            rod_target = args_cli.rod_mid_target
            phase = "rod_midpoint_rest"
        else:
            elapsed -= args_cli.rod_rest_duration
            amplitude = 0.5 * (args_cli.rod_extend_target - args_cli.rod_retract_target)
            rod_target = args_cli.rod_mid_target + amplitude * math.sin(0.5 * math.pi * elapsed / half_period)
            phase = "oscillate_extend" if rod_target >= args_cli.rod_mid_target else "oscillate_retract"

    return arm_action, normalized_joint_action(rod_target, ROD_LIMITS), gripper_action, phase, rod_target


def _cheatcode_actions(env, args_cli) -> tuple[torch.Tensor, str, float]:
    actions = blank_actions(env)
    if actions.shape[1] < MANIPULATOR_ACTION_SLICE.stop:
        return actions, "disabled", float("nan")

    arm_action, rod_action, gripper_action, phase, rod_target = _rod_test_actions(args_cli)
    actions[:, MANIPULATOR_ACTION_SLICE] = torch.tensor(
        [arm_action, rod_action, gripper_action],
        dtype=actions.dtype,
        device=actions.device,
    )
    return actions, phase, rod_target


def _rod_joint_position(env) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    if not hasattr(_rod_joint_position, "joint_id"):
        joint_ids, _ = robot.find_joints("carbon_rod_joint")
        if len(joint_ids) != 1:
            raise RuntimeError(f"Expected one joint named carbon_rod_joint, found {len(joint_ids)}")
        _rod_joint_position.joint_id = joint_ids[0]
    return robot.data.joint_pos[:, _rod_joint_position.joint_id]


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    del agent_cfg
    env_cfg.scene.num_envs = args_cli.num_envs
    disable_demo_resets(env_cfg, args_cli.keep_reset_terminations)

    env = gym.make(args_cli.task, cfg=env_cfg)
    obs = env.reset()
    del obs

    print(
        "rod-only cheatcode ready: "
        f"mode={args_cli.mode}, action_dim={env.unwrapped.action_manager.total_action_dim}, "
        f"rod_limits={ROD_LIMITS}, rod_retract={args_cli.rod_retract_target}, "
        f"rod_mid={args_cli.rod_mid_target}, rod_extend={args_cli.rod_extend_target}"
    )
    if args_cli.list_joints:
        print_joint_names(env)

    dt = env.unwrapped.step_dt
    last_print_time = 0.0

    while simulation_app.is_running():
        start_time = time.time()
        actions, rod_phase, rod_target = _cheatcode_actions(env, args_cli)

        if args_cli.print_interval > 0.0 and start_time - last_print_time >= args_cli.print_interval:
            rod_pos = _rod_joint_position(env)
            print(
                "rod-only cheatcode: "
                f"rod_phase={rod_phase}, "
                f"rod_target={rod_target: .4f} m, "
                f"rod_pos={rod_pos[0].item(): .4f} m"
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
