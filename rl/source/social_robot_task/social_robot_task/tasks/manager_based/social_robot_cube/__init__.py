import gymnasium as gym

from . import agents


gym.register(
    id="SocialRobot-Cube-GroundTruth-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.social_robot_cube_env_cfg:SocialRobotCubeGroundTruthEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SocialRobotCubePPORunnerCfg",
    },
)

gym.register(
    id="SocialRobot-Cube-GroundTruth-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.social_robot_cube_env_cfg:SocialRobotCubeGroundTruthEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SocialRobotCubePPORunnerCfg",
    },
)

