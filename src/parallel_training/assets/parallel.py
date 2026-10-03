"""Isaac Lab asset configuration for the X-Pang parallel-ankle humanoid."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg

from parallel_training.assets.parallel_usd import spawn_parallel_mjcf

ASSET_ROOT = Path(__file__).resolve().parent / "data"
MJCF_PATH = ASSET_ROOT / "mjcf" / "xpang_urdf_aligned.xml"

PARALLEL_ROBOT_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

PARALLEL_ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        func=spawn_parallel_mjcf,
        asset_path=str(MJCF_PATH),
        fix_base=False,
        merge_mesh=False,
        self_collision=False,
        activate_contact_sensors=True,
        import_physics_scene=False,
        run_asset_transformer=False,
        run_multi_physics_conversion=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            solver_position_iteration_count=100,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.82),
        joint_pos={
            "left_hip_pitch_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.45,
            "left_ankle_pitch_joint": 0.0,
            "left_ankle_roll_joint": 0.0,
            "right_hip_pitch_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.45,
            "right_ankle_pitch_joint": 0.0,
            "right_ankle_roll_joint": 0.0,
            ".*ankle_rocker_[ab]_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hips": DCMotorCfg(
            joint_names_expr=[".*_hip_.*_joint"],
            effort_limit=90.0,
            saturation_effort=90.0,
            velocity_limit=16.0,
            stiffness=0.0,
            damping=0.0,
        ),
        "knees": DCMotorCfg(
            joint_names_expr=[".*_knee_joint"],
            effort_limit=150.0,
            saturation_effort=150.0,
            velocity_limit=14.65,
            stiffness=0.0,
            damping=0.0,
        ),
        "ankle_motors": DCMotorCfg(
            joint_names_expr=[".*_ankle_rocker_[ab]_joint"],
            effort_limit=36.0,
            saturation_effort=36.0,
            velocity_limit=8.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
