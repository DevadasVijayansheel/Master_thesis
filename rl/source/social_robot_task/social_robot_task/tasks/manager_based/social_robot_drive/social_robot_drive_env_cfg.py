import math
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import JointPositionActionCfg, JointVelocityActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .mdp import rewards as social_rewards


_SOCIAL_ROBOT_ROOT = Path(__file__).resolve().parents[7]
SOCIAL_ROBOT_USD = os.getenv("SOCIAL_ROBOT_USD_PATH", str(_SOCIAL_ROBOT_ROOT / "robot5.0.usd"))

DRIVE_JOINTS = ["left_drive_joint", "right_drive_joint"]
MANIPULATOR_JOINTS = [
    "arm_joint",
    "carbon_rod_joint",
    "silicon_gripper_right",
    "silicon_gripper_left",
    "gripper_joint",
]


@configclass
class SocialRobotSceneCfg(InteractiveSceneCfg):
    """Flat-ground scene for the social mobile manipulator."""

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=SOCIAL_ROBOT_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=5.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
            ),
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.05),
            joint_pos={
                "arm_joint": 0.0,
                "carbon_rod_joint": 0.0,
                "silicon_gripper_right": 0.0,
                "silicon_gripper_left": 0.0,
                "gripper_joint": 0.0,
            },
        ),
        actuators={
            "drive": ImplicitActuatorCfg(
                joint_names_expr=DRIVE_JOINTS,
                effort_limit_sim=30.0,
                velocity_limit_sim=20.0,
                stiffness=0.0,
                damping=8.0,
            ),
            "manipulator": ImplicitActuatorCfg(
                joint_names_expr=MANIPULATOR_JOINTS,
                effort_limit_sim=20.0,
                velocity_limit_sim=2.0,
                stiffness=80.0,
                damping=8.0,
            ),
        },
    )

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            )
        ),
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=False,
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(
            intensity=900.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """Velocity commands for differential-drive policy learning."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 8.0),
        rel_standing_envs=0.05,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 0.8),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-1.2, 1.2),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class ActionsCfg:
    """Wheel velocity actions plus low-rate manipulator position actions."""

    drive_velocity = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=DRIVE_JOINTS,
        scale=10.0,
        preserve_order=True,
        use_default_offset=True,
    )

    arm_position = JointPositionActionCfg(
        asset_name="robot",
        joint_names=MANIPULATOR_JOINTS,
        scale=0.25,
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """State observations for the drive policy."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.03, n_max=0.03))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.03, n_max=0.03))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.02, n_max=0.02))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.005, n_max=0.005))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.05, n_max=0.05))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.25, 0.25), "y": (-0.25, 0.25), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (-0.05, 0.05),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.02, 0.02),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    track_lin_vel_x_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.20)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.8,
        params={"command_name": "base_velocity", "std": math.sqrt(0.20)},
    )
    no_sideways_motion = RewTerm(func=social_rewards.lateral_velocity_l2, weight=-0.5)
    vertical_motion = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-6)
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-0.05)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 5.0},
    )


@configclass
class SocialRobotDriveEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for the social differential-drive robot."""

    scene: SocialRobotSceneCfg = SocialRobotSceneCfg(num_envs=256, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        super().__post_init__()

        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.viewer.eye = (4.0, -4.0, 3.0)
        self.viewer.lookat = (0.0, 0.0, 0.4)

        self.scene.contact_forces.update_period = self.sim.dt


class SocialRobotDriveEnvCfg_PLAY(SocialRobotDriveEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 3.0
        self.observations.policy.enable_corruption = False
