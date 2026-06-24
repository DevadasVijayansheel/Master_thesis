import math
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import JointVelocityActionCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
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

from . import mdp


_SOCIAL_ROBOT_ROOT = Path(__file__).resolve().parents[7]
SOCIAL_ROBOT_ASSET_DIR = Path(
    os.getenv("SOCIAL_ROBOT_ASSET_DIR", str(_SOCIAL_ROBOT_ROOT / "assets"))
)

_DEFAULT_ASSET_ROBOT_USD = SOCIAL_ROBOT_ASSET_DIR / "robot5.0.usd"
_DEFAULT_ROOT_ROBOT_USD = _SOCIAL_ROBOT_ROOT / "robot5.0.usd"

SOCIAL_ROBOT_USD = os.getenv(
    "SOCIAL_ROBOT_USD_PATH",
    str(_DEFAULT_ASSET_ROBOT_USD if _DEFAULT_ASSET_ROBOT_USD.exists() else _DEFAULT_ROOT_ROBOT_USD),
)
CUBE_USD = os.getenv("SOCIAL_ROBOT_CUBE_USD_PATH", str(SOCIAL_ROBOT_ASSET_DIR / "cube.usd"))
GROUND_PLANE_USD = os.getenv("SOCIAL_ROBOT_GROUND_PLANE_USD_PATH", str(SOCIAL_ROBOT_ASSET_DIR / "ground_plane.usd"))

CUBE_SIZE_M = float(os.getenv("SOCIAL_ROBOT_CUBE_SIZE_M", "0.05"))
STOP_DISTANCE_FROM_CUBE_FACE_M = float(os.getenv("SOCIAL_ROBOT_STOP_DISTANCE_FROM_CUBE_FACE_M", "0.15"))
STOP_DISTANCE_TOLERANCE_M = float(os.getenv("SOCIAL_ROBOT_STOP_DISTANCE_TOLERANCE_M", "0.02"))
STOP_HEADING_TOLERANCE_RAD = float(os.getenv("SOCIAL_ROBOT_STOP_HEADING_TOLERANCE_RAD", "0.08"))

DRIVE_JOINTS = ["left_drive_joint", "right_drive_joint"]
MANIPULATOR_JOINTS = [
    "arm_joint",
    "carbon_rod_joint",
    "silicon_gripper_left",
    "silicon_gripper_right",
]
PASSIVE_JOINTS = [
    "gripper_joint",
    "caster_joint_left_joint",
    "small_leftt_wheel_joint",
    "caster_joint_right_joint",
    "small_right_wheel_joint",
]


@configclass
class SocialRobotCubeSceneCfg(InteractiveSceneCfg):
    """Social robot scene with robot, cube, and ground-plane USD assets."""

    robot: ArticulationCfg = ArticulationCfg(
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
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                "arm_joint": 0.3925,
                "carbon_rod_joint": 0.0,
                "silicon_gripper_left": -0.015,
                "silicon_gripper_right": -0.015,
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
                effort_limit_sim=80.0,
                velocity_limit_sim=8.0,
                stiffness=200.0,
                damping=8.0,
            ),
            "passive": ImplicitActuatorCfg(
                joint_names_expr=PASSIVE_JOINTS,
                effort_limit_sim=0.0,
                velocity_limit_sim=100.0,
                stiffness=0.0,
                damping=0.0,
            ),
        },
    )

    ground_plane: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ground_plane",
        spawn=sim_utils.UsdFileCfg(
            usd_path=GROUND_PLANE_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=sim_utils.UsdFileCfg(
            usd_path=CUBE_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=5.0),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(1.0, 0.0, 0.05),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=False,
    )

    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(
            intensity=900.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """No sampled command is needed; the cube is the ground-truth goal."""

    null = None


@configclass
class ActionsCfg:
    """Action specifications for mobile-base reaching with the manipulator held controllable."""

    drive_velocity: ActionTerm = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=DRIVE_JOINTS,
        scale=10.0,
        preserve_order=True,
        use_default_offset=True,
    )

    joint_position: ActionTerm = mdp.SocialRobotJointPositionActionCfg(
        asset_name="robot",
        arm_joint_name="arm_joint",
        rod_joint_name="carbon_rod_joint",
        left_gripper_joint_name="silicon_gripper_left",
        right_gripper_joint_name="silicon_gripper_right",
        arm_limits=(0.0, 0.785),
        rod_limits=(0.0, 0.5),
        gripper_limits=(-0.015, 0.012),
    )


@configclass
class ObservationsCfg:
    """Ground-truth observations for robot and cube state."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.03, n_max=0.03))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.03, n_max=0.03))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.02, n_max=0.02))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.005, n_max=0.005))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.05, n_max=0.05))
        cube_pos_b = ObsTerm(
            func=mdp.object_position_in_robot_yaw_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("cube"),
            },
        )
        cube_heading_error = ObsTerm(
            func=mdp.object_heading_error,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("cube"),
            },
        )
        cube_distance = ObsTerm(
            func=mdp.object_distance,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("cube"),
            },
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset randomization for robot and cube."""

    reset_robot_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15), "yaw": (-math.pi, math.pi)},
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
            "asset_cfg": SceneEntityCfg("robot", joint_names=MANIPULATOR_JOINTS),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    reset_drive_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=DRIVE_JOINTS),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    randomize_cube_pose = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            "pose_range": {
                "x": (-0.2, 0.8),
                "y": (-0.6, 0.6),
                "z": (0.0, 0.0),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )


@configclass
class RewardsCfg:
    cube_standoff_tracking = RewTerm(
        func=mdp.base_to_cube_standoff_tanh,
        weight=3.0,
        params={
            "stop_distance": STOP_DISTANCE_FROM_CUBE_FACE_M,
            "cube_size": CUBE_SIZE_M,
            "std": 0.15,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("cube"),
        },
    )
    cube_distance_tracking = RewTerm(
        func=mdp.base_to_cube_distance_tanh,
        weight=0.5,
        params={
            "std": 0.6,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("cube"),
        },
    )
    cube_heading_tracking = RewTerm(
        func=mdp.base_to_cube_heading_tanh,
        weight=0.5,
        params={
            "std": 0.8,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("cube"),
        },
    )
    reached_standoff_bonus = RewTerm(
        func=mdp.base_to_cube_standoff_success_bonus,
        weight=10.0,
        params={
            "stop_distance": STOP_DISTANCE_FROM_CUBE_FACE_M,
            "cube_size": CUBE_SIZE_M,
            "distance_tolerance": STOP_DISTANCE_TOLERANCE_M,
            "heading_tolerance": STOP_HEADING_TOLERANCE_RAD,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("cube"),
        },
    )
    lateral_velocity = RewTerm(func=mdp.lateral_velocity_l2, weight=-0.5)
    vertical_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-6)
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-0.05)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    reached_cube_standoff = DoneTerm(
        func=mdp.reached_cube_standoff,
        params={
            "stop_distance": STOP_DISTANCE_FROM_CUBE_FACE_M,
            "cube_size": CUBE_SIZE_M,
            "distance_tolerance": STOP_DISTANCE_TOLERANCE_M,
            "heading_tolerance": STOP_HEADING_TOLERANCE_RAD,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("cube"),
        },
    )
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 5.0},
    )


@configclass
class SocialRobotCubeGroundTruthEnvCfg(ManagerBasedRLEnvCfg):
    """Ground-truth cube-reaching task for the social mobile manipulator."""

    ground_truth: bool = True

    scene: SocialRobotCubeSceneCfg = SocialRobotCubeSceneCfg(num_envs=256, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg | None = None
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
        self.viewer.lookat = (0.5, 0.0, 0.4)

        self.scene.contact_forces.update_period = self.sim.dt


class SocialRobotCubeGroundTruthEnvCfg_PLAY(SocialRobotCubeGroundTruthEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 16
        self.scene.env_spacing = 3.0
