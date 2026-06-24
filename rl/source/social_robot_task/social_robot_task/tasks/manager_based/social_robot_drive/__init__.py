import gymnasium as gym

from . import agents


gym.register(
    id="SocialRobot-Drive-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.social_robot_drive_env_cfg:SocialRobotDriveEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SocialRobotDrivePPORunnerCfg",
    },
)

gym.register(
    id="SocialRobot-Drive-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.social_robot_drive_env_cfg:SocialRobotDriveEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SocialRobotDrivePPORunnerCfg",
    },
)
