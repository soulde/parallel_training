"""Newton/MJWarp robot asset configuration for the X-Pang humanoid."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg

from .joints import AMP_JOINT_NAMES, MOTOR_CONTROL_JOINT_NAMES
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

def motor_position_robot_cfg(
    stiffness_by_joint: dict[str, float], damping_by_joint: dict[str, float]
) -> ArticulationCfg:
    """Build a direct-motor articulation using gains resolved by the task deploy."""
    groups = {
        "hip_pitch": ("left_hip_pitch_joint", "right_hip_pitch_joint"),
        "hip_roll_yaw": (
            "left_hip_roll_joint", "left_hip_yaw_joint", "right_hip_roll_joint", "right_hip_yaw_joint"
        ),
        "knees": ("left_knee_joint", "right_knee_joint"),
        "ankle_motors": tuple(name for name in MOTOR_CONTROL_JOINT_NAMES if "ankle_rocker" in name),
    }
    actuators = {}
    for group, joints in groups.items():
        kp_values = {float(stiffness_by_joint[joint]) for joint in joints}
        kd_values = {float(damping_by_joint[joint]) for joint in joints}
        if len(kp_values) != 1 or len(kd_values) != 1:
            raise ValueError(f"deploy gains differ within Isaac Lab actuator group {group}")
        actuators[group] = PARALLEL_NEWTON_ROBOT_CFG.actuators[group].replace(
            stiffness=kp_values.pop(), damping=kd_values.pop()
        )
    return PARALLEL_NEWTON_ROBOT_CFG.replace(actuators=actuators)
