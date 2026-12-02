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
from .resources import MJCF_PATH, PARALLEL_V2_MJCF_PATH, URDF_PATH, get_asset_path

__version__ = "0.2.0"

__all__ = [
    "ACTUAL_ANKLE_JOINT_NAMES",
    "AMP_JOINT_NAMES",
    "DIRECT_JOINT_NAMES",
    "MJCF_PATH",
    "MOTOR_CONTROL_JOINT_NAMES",
    "MOTOR_JOINT_NAMES",
    "PARALLEL_V2_MJCF_PATH",
    "PASSIVE_ANKLE_COORDINATE_NAMES",
    "PASSIVE_ANKLE_JOINT_NAMES",
    "ROD_JOINT_NAMES",
    "URDF_PATH",
    "VIRTUAL_ANKLE_JOINT_NAMES",
    "actual_to_virtual_ankle",
    "get_asset_path",
    "virtual_to_actual_ankle_torque",
]

_ANKLE_MAPPING_EXPORTS = {
    "ACTUAL_ANKLE_JOINT_NAMES",
    "VIRTUAL_ANKLE_JOINT_NAMES",
    "actual_to_virtual_ankle",
    "virtual_to_actual_ankle_torque",
}


def __getattr__(name: str):
    """Load tensor-based ankle helpers only when a caller requests them."""
    if name in _ANKLE_MAPPING_EXPORTS:
        from importlib import import_module

        module = import_module(".ankle_mapping", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
