"""Compatibility imports for the separately installable ``parallel_asset`` package."""

from parallel_asset import (
    ACTUAL_ANKLE_JOINT_NAMES,
    VIRTUAL_ANKLE_JOINT_NAMES,
    actual_to_virtual_ankle,
    virtual_to_actual_ankle_torque,
)

__all__ = [
    "ACTUAL_ANKLE_JOINT_NAMES",
    "VIRTUAL_ANKLE_JOINT_NAMES",
    "actual_to_virtual_ankle",
    "virtual_to_actual_ankle_torque",
]
