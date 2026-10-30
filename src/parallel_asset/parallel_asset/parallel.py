"""Newton/MJWarp robot asset configuration for the X-Pang humanoid."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg

from .actuator_gains import compute_joint_gains
from .joints import AMP_JOINT_NAMES
from .resources import MJCF_PATH, get_asset_path

ASSET_ROOT = get_asset_path("description")
PARALLEL_ROBOT_JOINT_NAMES = AMP_JOINT_NAMES

_GROUP_STIFFNESS, _GROUP_DAMPING = compute_joint_gains()

PARALLEL_NEWTON_ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        asset_path=str(MJCF_PATH),
        fix_base=False,
        merge_mesh=False,
        self_collision=True,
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
        "hip_pitch": DCMotorCfg(
            joint_names_expr=[".*_hip_pitch_joint"],
            effort_limit=150.0,
            saturation_effort=150.0,
            velocity_limit=14.0,
            stiffness=0.0,
            damping=0.0,
        ),
        "hip_roll_yaw": DCMotorCfg(
            joint_names_expr=[".*_hip_(roll|yaw)_joint"],
            effort_limit=90.0,
            saturation_effort=90.0,
            velocity_limit=15.0,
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
            velocity_limit=17.0,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)

# Standard JointPositionAction uses these DCMotor PD gains for direct motor control.
# Keep the zero-gain asset above unchanged for tasks with custom effort control.
PARALLEL_MOTOR_POSITION_ROBOT_CFG = PARALLEL_NEWTON_ROBOT_CFG.replace(
    actuators={
        "hip_pitch": PARALLEL_NEWTON_ROBOT_CFG.actuators["hip_pitch"].replace(
            stiffness=_GROUP_STIFFNESS["hip_pitch"], damping=_GROUP_DAMPING["hip_pitch"]
        ),
        "hip_roll_yaw": PARALLEL_NEWTON_ROBOT_CFG.actuators["hip_roll_yaw"].replace(
            stiffness=_GROUP_STIFFNESS["hip_roll_yaw"], damping=_GROUP_DAMPING["hip_roll_yaw"]
        ),
        "knees": PARALLEL_NEWTON_ROBOT_CFG.actuators["knees"].replace(
            stiffness=_GROUP_STIFFNESS["hip_pitch"], damping=_GROUP_DAMPING["hip_pitch"]
        ),
        "ankle_motors": PARALLEL_NEWTON_ROBOT_CFG.actuators["ankle_motors"].replace(
            stiffness=_GROUP_STIFFNESS["ankle_motors"], damping=_GROUP_DAMPING["ankle_motors"]
        ),
    }
)
