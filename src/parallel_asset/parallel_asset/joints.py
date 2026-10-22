"""Canonical joint names and orders for the parallel-ankle robot."""

AMP_JOINT_NAMES = (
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

DIRECT_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
)

MOTOR_JOINT_NAMES = (
    "left_ankle_rocker_a_joint",
    "left_ankle_rocker_b_joint",
    "right_ankle_rocker_a_joint",
    "right_ankle_rocker_b_joint",
)

MOTOR_CONTROL_JOINT_NAMES = DIRECT_JOINT_NAMES + MOTOR_JOINT_NAMES

PASSIVE_ANKLE_JOINT_NAMES = (
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
PASSIVE_ANKLE_COORDINATE_NAMES = ("ankle_pitch", "ankle_roll")

ROD_JOINT_NAMES = tuple(
    f"{side}_ankle_rod_{chain}_joint" for side in ("left", "right") for chain in "ab"
)

ROD_EQUALITY_NAMES = tuple(f"{side}_chain_{chain}" for side in ("left", "right") for chain in "ab")

RSI_JOINT_NAMES = tuple(
    f"{side}_{suffix}_joint"
    for side in ("left", "right")
    for suffix in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_rocker_a",
        "ankle_rod_a",
        "ankle_rocker_b",
        "ankle_rod_b",
        "ankle_pitch",
        "ankle_roll",
    )
)
