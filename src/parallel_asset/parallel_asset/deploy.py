"""Load and validate task deployment contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft7Validator

from .joints import AMP_JOINT_NAMES, MOTOR_CONTROL_JOINT_NAMES
from .resources import get_asset_path

SCHEMA_PATH = get_asset_path("deploy/schemas/deploy.schema.json")


def load_deploy(relative_path: str) -> dict[str, Any]:
    """Load a named package deployment document and validate its contract."""
    path = get_asset_path(relative_path)
    deploy = json.loads(path.read_text())
    validate_deploy(deploy)
    return deploy


def validate_deploy(deploy: Mapping[str, object]) -> None:
    schema = json.loads(SCHEMA_PATH.read_text())
    errors = sorted(Draft7Validator(schema).iter_errors(deploy), key=lambda e: list(map(str, e.path)))
    if errors:
        err = errors[0]
        field = ".".join(str(part) for part in err.absolute_path) or "deploy"
        raise ValueError(f"{field}: {err.message}")
    _assert_finite(deploy)

    from .profile import load_profile

    profile = load_profile()
    order = list(MOTOR_CONTROL_JOINT_NAMES)
    if deploy["joint_order"] != order:
        raise ValueError("joint order must match the canonical motor-control order")
    if deploy["profile"] != "description/profile.json" or deploy["model"] != "description/mjcf/xpang_urdf_aligned.xml":
        raise ValueError("profile/model references must resolve to the canonical closed-chain asset")
    if deploy["amp"]["reference_joint_order"] != list(AMP_JOINT_NAMES):
        raise ValueError("AMP reference joint order does not match the canonical AMP order")
    if deploy["amp"]["feature_dim"] != 36:
        raise ValueError("AMP feature dimension must match the configured 36-dimensional reference")
    if deploy["amp"]["key_body_names"] != ["left_ankle_roll_link", "right_ankle_roll_link"]:
        raise ValueError("AMP key body order must match the task configuration")
    task = deploy["task"]
    if task["gym_id"] != "ParallelTraining-Amp-Parallel-Motor-Flat":
        raise ValueError("task.gym_id does not identify the direct-motor flat AMP task")
    if task["simulation_dt"] != 0.005 or task["decimation"] != 4 or task["action_dim"] != 12:
        raise ValueError("task simulation rate, decimation, and action dimension differ from the environment config")
    if any(body not in profile["bodies"] for body in deploy["amp"]["key_body_names"]):
        raise ValueError("amp.key_body_names contains a body absent from the robot profile")
    if not math.isclose(deploy["step_dt"], task["simulation_dt"] * task["decimation"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("step_dt must equal simulation_dt * decimation")
    if not math.isclose(deploy["step_dt"], 0.02, rel_tol=0, abs_tol=1e-12):
        raise ValueError("step_dt must match the task's effective 0.02 second control period")
    if task["command_ranges"] != {"lin_vel_x": [-1.0, 2.0], "lin_vel_y": [-0.5, 0.5], "ang_vel_z": [-1.0, 1.0]}:
        raise ValueError("task.command_ranges differ from the configured velocity-command ranges")

    action_terms = {key: value for key, value in deploy["actions"].items() if key != "concat"}
    if list(action_terms) != ["motor_position"]:
        raise ValueError("actions must contain the single motor_position action term")
    action = action_terms["motor_position"]
    if action["type"] != "joint_position" or action["joints"] != order or action["dim"] != [12]:
        raise ValueError("motor_position action must follow the canonical 12-joint motor order")
    if action["scale"] != 0.5 or action.get("offset") != [0.0] * 12 or action.get("clip") != [[-100.0, 100.0]] * 12:
        raise ValueError("motor_position action scale/offset differs from the effective task action")

    gains = deploy["actuator"]
    from .actuator_gains import compute_position_gains

    computed_gains = compute_position_gains()
    motor_by_joint = [
        "A10020", "A8112", "A8112", "A10020",
        "A10020", "A8112", "A8112", "A10020",
        "A4310", "A4310", "A4310", "A4310",
    ]
    expected_stiffness = [computed_gains[motor][0] for motor in motor_by_joint]
    expected_damping = [computed_gains[motor][1] for motor in motor_by_joint]
    if any(not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
           for actual, expected in zip(gains["stiffness"], expected_stiffness)):
        raise ValueError("actuator.stiffness must be computed from motor_tuning and identified inertia")
    if any(not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
           for actual, expected in zip(gains["damping"], expected_damping)):
        raise ValueError("actuator.damping must be computed from motor_tuning and identified inertia")
    if expected_damping[1] > 5.0:
        raise ValueError("A8112 damping gain exceeds its 0-5 setting range")
    if len(gains["stiffness"]) != len(profile["joint_order"]) or len(gains["damping"]) != len(profile["joint_order"]):
        raise ValueError("actuator gain vectors must follow the canonical joint order")

    observations = deploy["observations"]
    expected_dims = {"policy": 45, "critic": 48, "amp": 36}
    concat = observations.get("concat", {})
    term_dims = {key: value["dim"][0] for key, value in observations.items() if key != "concat"}
    for term_name, term in observations.items():
        if term_name == "concat" or "joints" not in term:
            continue
        if term["joints"] != order:
            raise ValueError(f"observations.{term_name}.joints must match the motor-control order")
    for group, expected_dim in expected_dims.items():
        if group not in concat:
            raise ValueError(f"observations.concat.{group} is required")
        keys = concat[group]["keys"]
        if any(key not in term_dims for key in keys):
            raise ValueError(f"observations.concat.{group} references an unknown observation term")
        actual_dim = sum(term_dims[key] for key in keys)
        task_dim = task.get(f"{group}_observation_dim", deploy["amp"]["feature_dim"])
        if actual_dim != expected_dim or task_dim != expected_dim:
            raise ValueError(f"observations.concat.{group} dimension does not match task configuration")


def _assert_finite(value: object, path: str = "deploy") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _assert_finite(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_finite(child, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must contain only finite numbers")
