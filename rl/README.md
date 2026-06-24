# Social Robot RL Experiments

This directory is an IsaacLab editable extension for reinforcement-learning and scripted-control experiments with the `social_robot` differential-drive mobile manipulator.

It provides:

- Manager-based IsaacLab RL tasks for drive velocity tracking and cube standoff reaching.
- RSL-RL PPO runner configurations for training and playback.
- Custom MDP terms for cube-relative observations, rewards, terminations, and manipulator actions.
- Direct-control "cheatcode" scripts for debugging the drive wheels, arm, rod, gripper, and scripted cube-pick behavior.

## Folder Structure

```text
social_robot/rl/
├── README.md
├── pyproject.toml
├── setup.py
├── scripts/
│   ├── cheatcode_arm_joint.py
│   ├── cheatcode_common.py
│   ├── cheatcode_diff_drive.py
│   ├── cheatcode_gripper_joint.py
│   ├── cheatcode_pick_cube.py
│   ├── cheatcode_rod_joint.py
│   └── spawn_cube.py
└── source/
    └── social_robot_task/
        ├── config/
        │   └── extension.toml
        └── social_robot_task/
            ├── __init__.py
            └── tasks/
                ├── __init__.py
                └── manager_based/
                    ├── __init__.py
                    ├── social_robot_cube/
                    │   ├── __init__.py
                    │   ├── social_robot_cube_env_cfg.py
                    │   ├── agents/
                    │   │   ├── __init__.py
                    │   │   └── rsl_rl_ppo_cfg.py
                    │   └── mdp/
                    │       ├── __init__.py
                    │       ├── actions.py
                    │       ├── observations.py
                    │       ├── rewards.py
                    │       └── terminations.py
                    └── social_robot_drive/
                        ├── __init__.py
                        ├── social_robot_drive_env_cfg.py
                        ├── agents/
                        │   ├── __init__.py
                        │   └── rsl_rl_ppo_cfg.py
                        └── mdp/
                            ├── __init__.py
                            └── rewards.py
```

## File Contents

### Root Files

`README.md`

- This guide.
- Documents the package layout, task names, asset paths, training/play commands, scripted demos, and tuning parameters.

`pyproject.toml`

- Declares the Python build system.
- Uses `setuptools`, `wheel`, and `toml`.
- Points builds to `setuptools.build_meta`.

`setup.py`

- Installs this extension as the Python package `social_robot_task`.
- Reads metadata from `source/social_robot_task/config/extension.toml`.
- Finds packages under `source/social_robot_task`.
- Requires Python `>=3.10`.
- Adds `psutil` as an install dependency.
- Marks compatibility classifiers for Isaac Sim `5.0.0` and `5.1.0`.

### Extension Metadata

`source/social_robot_task/config/extension.toml`

- Defines IsaacLab extension metadata:
  - package title: `Social Robot RL Experiments`
  - version: `0.1.0`
  - category: `isaaclab`
  - Python module: `social_robot_task`
- Declares dependencies on:
  - `isaacsim.core.api`
  - `omni.kit.uiapp`

### Package Registration

`source/social_robot_task/social_robot_task/__init__.py`

- Imports `social_robot_task.tasks`.
- This makes task registration happen when the package is imported.

`source/social_robot_task/social_robot_task/tasks/__init__.py`

- Uses IsaacLab's `import_packages` helper to import task subpackages.
- This discovers and registers the manager-based Gym environments.
- Ignores utility/MDP-only packages during discovery.

`source/social_robot_task/social_robot_task/tasks/manager_based/__init__.py`

- Marker module for manager-based social-robot tasks.
- Imports `gymnasium` so task subpackages can register Gym environments.

### Drive Task

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_drive/__init__.py`

- Registers two Gym environment IDs:
  - `SocialRobot-Drive-v0`
  - `SocialRobot-Drive-Play-v0`
- Both use `isaaclab.envs:ManagerBasedRLEnv`.
- The train task points to `SocialRobotDriveEnvCfg`.
- The play task points to `SocialRobotDriveEnvCfg_PLAY`.
- Both use `SocialRobotDrivePPORunnerCfg` for RSL-RL.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_drive/social_robot_drive_env_cfg.py`

- Defines a flat-ground velocity-tracking task for the social robot.
- Loads the robot USD from `SOCIAL_ROBOT_USD_PATH` or defaults to `social_robot/robot5.0.usd`.
- Main classes:
  - `SocialRobotSceneCfg`: robot, ground plane, contact sensor, dome light.
  - `CommandsCfg`: sampled base velocity commands.
  - `ActionsCfg`: wheel velocity actions plus manipulator joint-position actions.
  - `ObservationsCfg`: base velocity, gravity, commands, joint state, and previous action.
  - `EventCfg`: reset randomization for base pose, base velocity, and joints.
  - `RewardsCfg`: velocity tracking, lateral-motion penalty, vertical-motion penalty, flat-orientation penalty, action-rate penalty, joint acceleration/torque penalties, and joint-limit penalty.
  - `TerminationsCfg`: timeout and illegal base contact.
  - `SocialRobotDriveEnvCfg`: default training config with `256` envs.
  - `SocialRobotDriveEnvCfg_PLAY`: small playback/debug config with `16` envs and no observation corruption.
- Drive joints:
  - `left_drive_joint`
  - `right_drive_joint`
- Manipulator joints:
  - `arm_joint`
  - `carbon_rod_joint`
  - `silicon_gripper_right`
  - `silicon_gripper_left`
  - `gripper_joint`

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_drive/agents/rsl_rl_ppo_cfg.py`

- PPO runner config for the drive task.
- Experiment name: `social_robot_drive`.
- Uses:
  - `24` rollout steps per env.
  - `2000` max iterations.
  - checkpoint save interval of `50`.
  - empirical normalization enabled.
  - actor/critic hidden layers `[256, 128, 64]`.
  - ELU activation.
  - adaptive learning rate with desired KL `0.01`.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_drive/agents/__init__.py`

- Marker module for drive-task agent configs.
- Keeps the `agents` package importable by the Gym task registration.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_drive/mdp/__init__.py`

- Documents that the first drive experiment mostly reuses IsaacLab locomotion velocity MDP terms.
- Keeps the namespace ready for custom drive MDP helpers.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_drive/mdp/rewards.py`

- Contains `lateral_velocity_l2`.
- Penalizes sideways body-frame velocity, which is useful because the robot is differential drive.

### Cube Ground-Truth Task

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/__init__.py`

- Registers two Gym environment IDs:
  - `SocialRobot-Cube-GroundTruth-v0`
  - `SocialRobot-Cube-GroundTruth-Play-v0`
- Both use `isaaclab.envs:ManagerBasedRLEnv`.
- The train task points to `SocialRobotCubeGroundTruthEnvCfg`.
- The play task points to `SocialRobotCubeGroundTruthEnvCfg_PLAY`.
- Both use `SocialRobotCubePPORunnerCfg` for RSL-RL.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/social_robot_cube_env_cfg.py`

- Defines a ground-truth cube-reaching/standoff task.
- Loads the robot, cube, and ground-plane USD assets.
- Main classes:
  - `SocialRobotCubeSceneCfg`: robot articulation, cube rigid object, ground-plane USD, contact sensor, dome light.
  - `CommandsCfg`: intentionally empty because the cube state is the goal.
  - `ActionsCfg`: wheel velocity action and custom bounded manipulator action.
  - `ObservationsCfg`: robot state plus cube position, cube heading error, cube distance, and previous action.
  - `EventCfg`: reset randomization for robot base, robot joints, drive joints, and cube pose.
  - `RewardsCfg`: cube standoff reward, cube-distance reward, cube-heading reward, standoff success bonus, and regularization penalties.
  - `TerminationsCfg`: timeout, cube-standoff success, and illegal base contact.
  - `SocialRobotCubeGroundTruthEnvCfg`: default training config with `256` envs.
  - `SocialRobotCubeGroundTruthEnvCfg_PLAY`: small playback/debug config with `16` envs.
- The task sets `ground_truth = True`.
- Action layout:
  - actions `0:2`: left/right wheel velocity command.
  - actions `2:5`: normalized `[arm, rod, gripper]`.
- Manipulator limits:
  - `arm_joint`: `0.0` to `0.785` rad.
  - `carbon_rod_joint`: `0.0` to `0.5` m.
  - `silicon_gripper_left/right`: `-0.015` open to `0.012` closed.
- Passive joints:
  - `gripper_joint`
  - `caster_joint_left_joint`
  - `small_leftt_wheel_joint`
  - `caster_joint_right_joint`
  - `small_right_wheel_joint`

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/agents/rsl_rl_ppo_cfg.py`

- PPO runner config for the cube task.
- Experiment name: `social_robot_cube_ground_truth`.
- Uses the same PPO structure as the drive task:
  - `24` rollout steps per env.
  - `2000` max iterations.
  - checkpoint save interval of `50`.
  - actor/critic hidden layers `[256, 128, 64]`.
  - ELU activation.
  - adaptive learning rate with desired KL `0.01`.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/agents/__init__.py`

- Marker module for cube-task agent configs.
- Keeps the `agents` package importable by the Gym task registration.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/mdp/__init__.py`

- Re-exports standard IsaacLab MDP terms.
- Re-exports custom cube-task actions, observations, rewards, and terminations.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/mdp/actions.py`

- Defines `SocialRobotJointPositionAction`.
- Maps three normalized manipulator actions to four real joint targets:
  - normalized arm action to `arm_joint`
  - normalized rod action to `carbon_rod_joint`
  - normalized gripper action to both `silicon_gripper_left` and `silicon_gripper_right`
- Clamps normalized inputs to `[-1, 1]`.
- Converts normalized inputs to configured physical joint limits.
- Defines `SocialRobotJointPositionActionCfg` with default joint names and limits.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/mdp/observations.py`

- Defines cube-relative ground-truth observation terms:
  - `object_position_in_robot_yaw_frame`: cube position relative to the robot, expressed in the robot yaw frame.
  - `object_heading_error`: signed heading error from robot forward direction to cube.
  - `object_distance`: planar robot-to-cube distance.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/mdp/rewards.py`

- Defines cube-reaching reward terms:
  - `base_to_cube_distance_tanh`: dense reward for moving close to cube center.
  - `base_to_cube_standoff_tanh`: dense reward for stopping at a target distance from the cube face.
  - `base_to_cube_heading_tanh`: dense reward for facing the cube.
  - `base_to_cube_success_bonus`: sparse reward for reaching a cube neighborhood.
  - `base_to_cube_standoff_success_bonus`: sparse reward for reaching the target standoff distance while facing the cube.
  - `lateral_velocity_l2`: sideways velocity penalty for differential-drive behavior.

`source/social_robot_task/social_robot_task/tasks/manager_based/social_robot_cube/mdp/terminations.py`

- Defines cube-reaching termination terms:
  - `reached_cube`: terminates when base-to-cube distance is below a threshold.
  - `reached_cube_standoff`: terminates when distance and heading are within configured tolerances.

### Scripted-Control Files

`scripts/cheatcode_common.py`

- Shared helpers used by all cheatcode scripts.
- Adds the extension source path to `sys.path` and imports task registrations.
- Provides reset-disabling helpers for demos.
- Provides caster stabilizer configuration.
- Provides fixed cube spawn setup.
- Creates zero action tensors with the correct env action dimension.
- Converts physical joint targets to normalized action values.
- Provides smooth interpolation helpers and joint-name printing.

`scripts/cheatcode_diff_drive.py`

- Direct differential-drive sandbox.
- Can hold, drive forward/reverse, spin, circle, follow a line, or drive to the cube.
- Converts desired linear/yaw velocity to left/right wheel speeds using wheel radius and wheel base.
- Optionally draws expected and actual track lines in the USD stage.
- Holds manipulator joints while testing base motion.
- Useful for checking wheel signs, yaw sign, caster behavior, and cube approach tuning.

`scripts/cheatcode_arm_joint.py`

- Direct arm-joint sandbox.
- Modes include hold, down, midpoint, cycle, swing, and oscillate.
- Keeps rod and gripper at chosen targets while testing the arm.
- Prints target and measured arm position at a configurable interval.

`scripts/cheatcode_rod_joint.py`

- Direct carbon-rod sandbox.
- Modes include hold, retract, extend, cycle, and oscillate.
- Keeps arm and gripper at fixed targets while testing the rod.
- Prints target and measured rod position.

`scripts/cheatcode_gripper_joint.py`

- Direct silicon-gripper sandbox.
- Modes include hold, open, close, cycle, and oscillate.
- Sends the same normalized gripper command to left and right gripper joints.
- Prints target and measured left/right gripper positions.

`scripts/cheatcode_pick_cube.py`

- Scripted cube-pick controller.
- Drives to the cube along a line, aligns with the cube centerline, lowers the arm with gripper open, closes the gripper, lifts, and holds.
- Includes track visualization.
- Includes caster stabilizer options.
- Supports stopping after alignment with `--stop-after-align`.
- Provides many tuning arguments for standoff distance, heading tolerance, wheel signs, arm/rod/gripper targets, and phase durations.

`scripts/spawn_cube.py`

- Spawns the cube task and runs similar scripted logic.
- Supports modes:
  - `hold`
  - `drive-to-cube`
  - `pick-cube`
- Lets you set cube dimensions and standoff using `--cube-length`, `--cube-width`, and `--cube-height`.
- Prints drive, tracking, joint, and grasp-status diagnostics.

## Task IDs

Use these task names with IsaacLab training, playback, and scripted controllers:

```text
SocialRobot-Drive-v0
SocialRobot-Drive-Play-v0
SocialRobot-Cube-GroundTruth-v0
SocialRobot-Cube-GroundTruth-Play-v0
```

## Assets and Environment Variables

The drive task defaults to:

```bash
social_robot/robot5.0.usd
```

Override the robot asset:

```bash
export SOCIAL_ROBOT_USD_PATH=/absolute/path/to/robot5.0.usd
```

The cube task defaults to:

```bash
social_robot/assets/robot5.0.usd
social_robot/assets/cube.usd
social_robot/assets/ground_plane.usd
```

If `social_robot/assets/robot5.0.usd` does not exist, the cube task falls back to:

```bash
social_robot/robot5.0.usd
```

Override cube-task assets:

```bash
export SOCIAL_ROBOT_ASSET_DIR=/absolute/path/to/social_robot/assets
export SOCIAL_ROBOT_USD_PATH=/absolute/path/to/robot5.0.usd
export SOCIAL_ROBOT_CUBE_USD_PATH=/absolute/path/to/cube.usd
export SOCIAL_ROBOT_GROUND_PLANE_USD_PATH=/absolute/path/to/ground_plane.usd
```

Override cube-task standoff parameters:

```bash
export SOCIAL_ROBOT_CUBE_SIZE_M=0.05
export SOCIAL_ROBOT_STOP_DISTANCE_FROM_CUBE_FACE_M=0.15
export SOCIAL_ROBOT_STOP_DISTANCE_TOLERANCE_M=0.02
export SOCIAL_ROBOT_STOP_HEADING_TOLERANCE_RAD=0.08
```

## Installation

Run from the IsaacLab repository root:

```bash
./isaaclab.sh -p -m pip install -e social_robot/rl
```

Quick import check:

```bash
./isaaclab.sh -p -c "import social_robot_task; print('social_robot_task import OK')"
```

List the registered tasks:

```bash
./isaaclab.sh -p -c "import gymnasium as gym; import social_robot_task; print([env_id for env_id in gym.registry.keys() if env_id.startswith('SocialRobot')])"
```

## Training Commands

Train the drive velocity-tracking policy:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task SocialRobot-Drive-v0 \
  --num_envs 256
```

Train the cube ground-truth standoff policy:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task SocialRobot-Cube-GroundTruth-v0 \
  --num_envs 256
```

Run smaller debug training:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task SocialRobot-Cube-GroundTruth-v0 \
  --num_envs 32 \
  --max_iterations 100
```

Headless training:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task SocialRobot-Cube-GroundTruth-v0 \
  --num_envs 256 \
  --headless
```

## Playback Commands

Play the drive task:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task SocialRobot-Drive-Play-v0 \
  --num_envs 16
```

Play the cube task:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task SocialRobot-Cube-GroundTruth-Play-v0 \
  --num_envs 16
```

Play a specific checkpoint by passing the usual IsaacLab/RSL-RL checkpoint arguments supported by your IsaacLab checkout, for example:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task SocialRobot-Cube-GroundTruth-Play-v0 \
  --num_envs 16 \
  --checkpoint /absolute/path/to/model.pt
```

## Scripted Demo Commands

Run these from the IsaacLab repository root.

Differential-drive cube approach:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_diff_drive.py \
  --task SocialRobot-Cube-GroundTruth-Play-v0 \
  --num_envs 1 \
  --mode drive-to-cube \
  --cube-x 0.8 \
  --cube-y 0.0
```

Line-follow drive test with track visualization:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_diff_drive.py \
  --mode line-follow \
  --show-tracks \
  --real-time
```

Arm test:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_arm_joint.py \
  --mode arm-swing \
  --num_envs 1 \
  --real-time
```

Rod test:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_rod_joint.py \
  --mode rod-cycle \
  --num_envs 1 \
  --real-time
```

Gripper test:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_gripper_joint.py \
  --mode gripper-cycle \
  --num_envs 1 \
  --real-time
```

Scripted pick-cube demo:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_pick_cube.py \
  --task SocialRobot-Cube-GroundTruth-Play-v0 \
  --num_envs 1 \
  --cube-x 0.8 \
  --cube-y 0.0 \
  --real-time
```

Stop after drive-and-align without attempting the arm/gripper pick:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_pick_cube.py \
  --stop-after-align \
  --cube-x 0.8 \
  --cube-y 0.0 \
  --real-time
```

Spawn cube and run scripted pick behavior:

```bash
./isaaclab.sh -p social_robot/rl/scripts/spawn_cube.py \
  --mode pick-cube \
  --cube-x 0.8 \
  --cube-y 0.0 \
  --real-time
```

List robot joints from a demo script:

```bash
./isaaclab.sh -p social_robot/rl/scripts/cheatcode_diff_drive.py \
  --list-joints \
  --mode hold
```

## Useful Script Arguments

Common arguments:

```text
--task                         Gym task ID.
--num_envs                     Number of parallel environments.
--real-time                    Sleep between steps to run close to real time.
--print-interval               Seconds between diagnostic prints.
--list-joints                  Print robot joint names.
--keep-reset-terminations      Keep normal task terminations enabled.
```

Drive tuning arguments:

```text
--wheel-radius                 Drive wheel radius in meters.
--wheel-base                   Distance between left and right wheels in meters.
--drive-scale                  JointVelocityActionCfg scale.
--left-wheel-sign              Flip left wheel command convention.
--right-wheel-sign             Flip right wheel command convention.
--yaw-sign                     Flip yaw-to-wheel convention.
--command-speed                Manual or line-follow forward speed.
--max-forward-speed            Maximum proportional drive-to-cube speed.
--max-yaw-rate                 Maximum yaw rate.
--distance-kp                  Distance controller gain.
--heading-kp                   Heading controller gain.
```

Cube/standoff arguments:

```text
--cube-x
--cube-y
--cube-size
--stop-distance
--distance-tolerance
--heading-tolerance
```

Manipulator arguments:

```text
--arm-down-target
--arm-mid-target
--arm-up-target
--arm-lift-target
--rod-retract-target
--rod-extend-target
--rod-grasp-target
--gripper-open-target
--gripper-close-target
```

## Control Surface Summary

Drive joints:

```text
left_drive_joint
right_drive_joint
```

Manipulator joints:

```text
arm_joint
carbon_rod_joint
silicon_gripper_left
silicon_gripper_right
gripper_joint
```

Cube-task normalized action vector:

```text
[left_wheel, right_wheel, arm, rod, gripper]
```

The custom manipulator action maps `[arm, rod, gripper]` to physical targets. The gripper command is applied to both silicon gripper joints in parallel.

## Development Notes

- Importing `social_robot_task` registers all task IDs.
- The `*-Play-v0` tasks use fewer environments and are intended for visual rollout/debugging.
- The cube task uses true simulator state, not camera perception.
- The scripted controllers disable some demo resets by default so the scene does not respawn immediately when a success or contact termination occurs.
- Use `--keep-reset-terminations` when you want the scripted demos to obey the original environment termination behavior.
- If the robot drives backward, spins the wrong way, or arcs incorrectly, tune `--left-wheel-sign`, `--right-wheel-sign`, and `--yaw-sign` before changing the environment code.
