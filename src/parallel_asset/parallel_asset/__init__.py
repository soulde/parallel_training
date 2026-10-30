"""Robot asset API for the parallel-ankle robot."""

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
    "AMP_JOINT_NAMES",
    "DIRECT_JOINT_NAMES",
    "MJCF_PATH",
    "MOTOR_CONTROL_JOINT_NAMES",
    "MOTOR_JOINT_NAMES",
    "PASSIVE_ANKLE_COORDINATE_NAMES",
    "PASSIVE_ANKLE_JOINT_NAMES",
    "ROD_JOINT_NAMES",
    "URDF_PATH",
    "get_asset_path",
]
