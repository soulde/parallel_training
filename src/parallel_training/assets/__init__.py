"""Assets and kinematic contracts for the parallel-ankle robot."""

from .ankle_mapping import (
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
