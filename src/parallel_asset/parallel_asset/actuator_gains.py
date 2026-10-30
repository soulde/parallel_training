"""Resolve deploy-selected actuator gains against a robot profile."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

GAIN_METHOD_EXPLICIT = "explicit"
GAIN_METHOD_NATURAL_FREQUENCY = "natural_frequency_damping_ratio"


def resolve_joint_gains(
    deploy: Mapping[str, Any], profile: Mapping[str, Any]
) -> tuple[dict[str, float], dict[str, float]]:
    """Resolve Kp/Kd by controlled joint from a deploy and identified profile."""
    actuator = deploy["actuator"]
    order = list(deploy["joint_order"])
    method = actuator.get("gain_method", GAIN_METHOD_EXPLICIT)

    if method == GAIN_METHOD_EXPLICIT:
        stiffness = _ordered_values(actuator, "stiffness", order)
        damping = _ordered_values(actuator, "damping", order)
    elif method == GAIN_METHOD_NATURAL_FREQUENCY:
        motor_by_joint = actuator.get("motor_by_joint")
        tuning = actuator.get("motor_tuning")
        stiffness, damping = {}, {}
        joints = profile["joints"]
        for joint in order:
            motor = motor_by_joint[joint]
            inertia = float(joints[joint]["actuator"]["armature"])
            frequency = float(tuning[motor]["natural_frequency_hz"])
            zeta = float(tuning[motor]["damping_ratio"])
            omega_n = 2.0 * math.pi * frequency
            stiffness[joint] = inertia * omega_n**2
            damping[joint] = 2.0 * zeta * inertia * omega_n
    else:
        raise ValueError(f"unsupported actuator.gain_method: {method}")

    return stiffness, damping


def _ordered_values(actuator: Mapping[str, Any], key: str, order: list[str]) -> dict[str, float]:
    values = actuator.get(key)
    return {joint: float(value) for joint, value in zip(order, values)}
