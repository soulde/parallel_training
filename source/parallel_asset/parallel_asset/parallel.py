"""Newton/MJWarp robot asset configuration for the X-Pang humanoid."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg

from .joints import AMP_JOINT_NAMES
from .resources import MJCF_PATH, get_asset_path

ASSET_ROOT = get_asset_path("description")
PARALLEL_ROBOT_JOINT_NAMES = AMP_JOINT_NAMES

PARALLEL_NEWTON_ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        asset_path=str(MJCF_PATH),
        fix_base=False,
        merge_mesh=False,
        self_collision=False,
        activate_contact_sensors=True,
        import_physics_scene=False,
        run_asset_transformer=False,
        run_multi_physics_conversion=True,
        articulation_props=None,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.82),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hips": DCMotorCfg(
            joint_names_expr=[".*_hip_.*_joint"],
            effort_limit=90.0,
            saturation_effort=90.0,
            velocity_limit=13.0,
            stiffness=0.0,
            damping=0.0,
        ),
        "knees": DCMotorCfg(
            joint_names_expr=[".*_knee_joint"],
            effort_limit=150.0,
            saturation_effort=150.0,
            velocity_limit=14.0,
            stiffness=0.0,
            damping=0.0,
        ),
        "ankle_motors": DCMotorCfg(
            joint_names_expr=[".*_ankle_rocker_[ab]_joint"],
            effort_limit=36.0,
            saturation_effort=36.0,
            velocity_limit=9.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)

# Standard JointPositionAction uses these DCMotor PD gains for direct motor control.
# Keep the zero-gain asset above unchanged for tasks with custom effort control.
PARALLEL_MOTOR_POSITION_ROBOT_CFG = PARALLEL_NEWTON_ROBOT_CFG.replace(
    actuators={
        name: actuator_cfg.replace(stiffness=20.0 if name == "ankle_motors" else 40.0, damping=1.0)
        for name, actuator_cfg in PARALLEL_NEWTON_ROBOT_CFG.actuators.items()
    }
)
