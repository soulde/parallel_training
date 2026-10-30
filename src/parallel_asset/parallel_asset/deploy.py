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
    """Load a named package deployment document without running contract checks."""
    path = get_asset_path(relative_path)
    return json.loads(path.read_text())


def validate_deploy(deploy: Mapping[str, object]) -> None:
    schema = json.loads(SCHEMA_PATH.read_text())
    errors = sorted(Draft7Validator(schema).iter_errors(deploy), key=lambda e: list(map(str, e.path)))
    if errors:
        err = errors[0]
        field = ".".join(str(part) for part in err.absolute_path) or "deploy"
        raise ValueError(f"{field}: {err.message}")
    _assert_finite(deploy)

    from .profile import load_profile

    profile = load_profile(deploy["profile"])
    from .profile import validate_profile

    validate_profile(profile)
    order = list(MOTOR_CONTROL_JOINT_NAMES)
    if deploy["joint_order"] != order:
        raise ValueError("joint order must match the canonical motor-control order")
    if deploy["amp"]["reference_joint_order"] != list(AMP_JOINT_NAMES):
        raise ValueError("AMP reference joint order does not match the canonical AMP order")
    if deploy["amp"]["feature_dim"] != 36:
        raise ValueError("AMP feature dimension must match the configured 36-dimensional reference")
    if deploy["amp"]["key_body_names"] != ["left_ankle_roll_link", "right_ankle_roll_link"]:
        raise ValueError("AMP key body order must match the task configuration")
    task = deploy["task"]
    if any(body not in profile["bodies"] for body in deploy["amp"]["key_body_names"]):
        raise ValueError("amp.key_body_names contains a body absent from the robot profile")
    if not math.isclose(deploy["step_dt"], task["simulation_dt"] * task["decimation"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("step_dt must equal simulation_dt * decimation")

    action_terms = {key: value for key, value in deploy["actions"].items() if key != "concat"}
    if list(action_terms) != ["motor_position"]:
        raise ValueError("actions must contain the single motor_position action term")
    action = action_terms["motor_position"]
    if action["type"] != "joint_position" or action["joints"] != order or action["dim"] != [len(order)]:
        raise ValueError("motor_position action must follow deploy.joint_order")

    from .actuator_gains import resolve_joint_gains

    stiffness, damping = resolve_joint_gains(deploy, profile)
    if damping["left_hip_roll_joint"] > 5.0:
        raise ValueError("A8112 damping gain exceeds its 0-5 setting range")
    if list(stiffness) != order or list(damping) != order:
        raise ValueError("actuator gains must follow deploy.joint_order")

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
