"""Robot asset API for the parallel-ankle robot."""

from .ankle_mapping import (
    ACTUAL_ANKLE_JOINT_NAMES,
    VIRTUAL_ANKLE_JOINT_NAMES,
    actual_to_virtual_ankle,
    virtual_to_actual_ankle_torque,
)
from .joints import (
    AMP_JOINT_NAMES,
    DIRECT_JOINT_NAMES,
    MOTOR_CONTROL_JOINT_NAMES,
    MOTOR_JOINT_NAMES,
    PASSIVE_ANKLE_COORDINATE_NAMES,
    PASSIVE_ANKLE_JOINT_NAMES,
    ROD_JOINT_NAMES,
)
from .resources import MJCF_PATH, URDF_PATH, get_asset_path

__version__ = "0.1.0"

__all__ = [
    "ACTUAL_ANKLE_JOINT_NAMES",
    "AMP_JOINT_NAMES",
    "DIRECT_JOINT_NAMES",
    "MJCF_PATH",
    "MOTOR_CONTROL_JOINT_NAMES",
    "MOTOR_JOINT_NAMES",
    "PASSIVE_ANKLE_COORDINATE_NAMES",
    "PASSIVE_ANKLE_JOINT_NAMES",
    "ROD_JOINT_NAMES",
    "URDF_PATH",
    "VIRTUAL_ANKLE_JOINT_NAMES",
    "actual_to_virtual_ankle",
    "get_asset_path",
    "virtual_to_actual_ankle_torque",
]
