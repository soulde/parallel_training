"""Compute position-PD gains from deployment tuning and identified inertia."""

from __future__ import annotations

import json
import math
from typing import Any

from .profile import load_profile
from .resources import get_asset_path

DEPLOY_CONFIG_PATH = get_asset_path("deploy/amp_motor_flat/deploy.json")
MOTOR_BY_JOINT = {
    "hip_pitch": "A10020",
    "hip_roll_yaw": "A8112",
    "knees": "A10020",
    "ankle_motors": "A4310",
}


def load_motor_tuning() -> dict[str, dict[str, float]]:
    """Read natural frequency and damping ratio from the canonical deploy file."""
    deploy: dict[str, Any] = json.loads(DEPLOY_CONFIG_PATH.read_text())
    tuning = deploy["actuator"]["motor_tuning"]
    return {
        motor: {
            "natural_frequency_hz": float(values["natural_frequency_hz"]),
            "damping_ratio": float(values["damping_ratio"]),
        }
        for motor, values in tuning.items()
    }


def compute_position_gains() -> dict[str, tuple[float, float]]:
    """Return per motor (Kp, Kd), using J from profile and tuning from deploy."""
    profile = load_profile()
    tuning = load_motor_tuning()
    gains: dict[str, tuple[float, float]] = {}
    for group, motor in MOTOR_BY_JOINT.items():
        del group  # The motor-to-group mapping documents the configuration contract.
        joint = {
            "A10020": "left_hip_pitch_joint",
            "A8112": "left_hip_roll_joint",
            "A4310": "left_ankle_rocker_a_joint",
        }[motor]
        inertia = float(profile["joints"][joint]["actuator"]["armature"])
        omega_n = 2.0 * math.pi * tuning[motor]["natural_frequency_hz"]
        zeta = tuning[motor]["damping_ratio"]
        gains[motor] = (inertia * omega_n**2, 2.0 * zeta * inertia * omega_n)
    return gains


def compute_joint_gains() -> tuple[dict[str, float], dict[str, float]]:
    """Return Kp and Kd maps keyed by actuator group."""
    gains = compute_position_gains()
    stiffness = {group: gains[motor][0] for group, motor in MOTOR_BY_JOINT.items()}
    damping = {group: gains[motor][1] for group, motor in MOTOR_BY_JOINT.items()}
    return stiffness, damping

