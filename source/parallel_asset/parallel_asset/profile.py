"""Load and validate the canonical closed-chain robot profile."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator

from .joints import (
    AMP_JOINT_NAMES,
    MOTOR_CONTROL_JOINT_NAMES,
    PASSIVE_ANKLE_JOINT_NAMES,
    ROD_EQUALITY_NAMES,
    ROD_JOINT_NAMES,
)
from .resources import MJCF_PATH, get_asset_path

PROFILE_PATH = get_asset_path("description/profile.json")
PROFILE_SCHEMA_PATH = get_asset_path("description/schemas/profile.schema.json")


def load_profile() -> dict[str, Any]:
    """Load the packaged profile and validate it against the model resources."""
    profile = json.loads(PROFILE_PATH.read_text())
    validate_profile(profile)
    return profile


def validate_profile(profile: Mapping[str, object]) -> None:
    """Raise ``ValueError`` when schema or MJCF references are inconsistent."""
    schema = json.loads(PROFILE_SCHEMA_PATH.read_text())
    errors = sorted(Draft202012Validator(schema).iter_errors(profile), key=lambda e: list(map(str, e.path)))
    if errors:
        err = errors[0]
        path = ".".join(str(part) for part in err.absolute_path) or "profile"
        raise ValueError(f"{path}: {err.message}")

    joints = profile["joints"]
    bodies = profile["bodies"]
    assert isinstance(joints, Mapping) and isinstance(bodies, Mapping)
    expected_order = list(MOTOR_CONTROL_JOINT_NAMES)
    if profile["joint_order"] != expected_order:
        raise ValueError("joint_order must exactly match the canonical 12 motor-control order")
    if set(joints) != _model_joint_names():
        raise ValueError("joints must enumerate every named movable MJCF joint exactly once")
    if set(bodies) != _model_body_names():
        raise ValueError("bodies must enumerate every MJCF body exactly once")
    if profile["root_body"] != "pelvis" or profile["root_body"] not in bodies:
        raise ValueError("root_body must resolve to the MJCF pelvis root")
    if profile["tracking_anchor_body"] not in bodies:
        raise ValueError("tracking_anchor_body must resolve to a declared MJCF body")

    groups = profile["joint_groups"]
    if not isinstance(groups, Mapping) or [name for group in groups.values() for name in group] != expected_order:
        raise ValueError("joint_groups must partition joint_order without changing its order")
    joint_orders = profile["joint_orders"]
    if not isinstance(joint_orders, Mapping):
        raise ValueError("joint_orders must be a mapping")
    if joint_orders.get("motor_control") != expected_order:
        raise ValueError("joint_orders.motor_control must match joint_order")
    if joint_orders.get("amp_reference") != list(AMP_JOINT_NAMES):
        raise ValueError("joint_orders.amp_reference must match the canonical AMP reference order")
    if joint_orders.get("passive_ankle") != list(PASSIVE_ANKLE_JOINT_NAMES):
        raise ValueError("joint_orders.passive_ankle must match the passive ankle joints")
    if joint_orders.get("rod") != list(ROD_JOINT_NAMES):
        raise ValueError("joint_orders.rod must match the closed-chain rod joints")
    if set(expected_order) & set(PASSIVE_ANKLE_JOINT_NAMES):
        raise ValueError("passive ankle joints must not appear in joint_order")

    model_bodies, model_joints, model_sites = _read_model()
    for body_name, actual in model_bodies.items():
        record = bodies[body_name]
        expected_parent, expected_joint = actual
        if record["parent_body"] != expected_parent:
            raise ValueError(f"bodies.{body_name}.parent_body does not match the MJCF")
        if record["parent_joint"] != expected_joint:
            raise ValueError(f"bodies.{body_name}.parent_joint does not match the MJCF")
    for joint_name, actual in model_joints.items():
        record = joints[joint_name]
        for field, expected in actual.items():
            if field in ("axis_xyz", "limits"):
                if field in record and not _numeric_equal(record[field], expected):
                    raise ValueError(f"joints.{joint_name}.{field} does not match the MJCF")
            elif field in record and record[field] != expected:
                raise ValueError(f"joints.{joint_name}.{field} does not match the MJCF")
        if joint_name in MOTOR_CONTROL_JOINT_NAMES and not {"default_position_rad", "actuator"} <= record.keys():
            raise ValueError(f"joints.{joint_name} requires a default position and actuator record")
    for site_name, body_name in profile["body_sites"].items():
        if site_name not in model_sites or model_sites[site_name] != body_name:
            raise ValueError(f"body_sites.{site_name} does not resolve to its MJCF body")
    if not set(ROD_EQUALITY_NAMES) <= _model_equality_names():
        raise ValueError("closed-chain MJCF is missing a required closure equality")


def _read_model() -> tuple[dict[str, tuple[str | None, str | None]], dict[str, dict[str, object]], dict[str, str]]:
    root = ET.parse(MJCF_PATH).getroot()
    body_records: dict[str, tuple[str | None, str | None]] = {}
    joint_records: dict[str, dict[str, object]] = {}
    site_records: dict[str, str] = {}
    actuators = {node.get("joint"): node for node in root.findall("./actuator/*")}
    for body in root.iter("body"):
        name = body.get("name")
        parent = _parent_body(root, body)
        joint = body.find("joint")
        joint_name = joint.get("name") if joint is not None else None
        body_records[name] = (parent, joint_name)
        for site in body.findall("site"):
            site_records[site.get("name")] = name
        if joint is None:
            continue
        kind = {"hinge": "revolute", "slide": "prismatic", "ball": "ball"}.get(joint.get("type"), joint.get("type"))
        item: dict[str, object] = {"type": kind, "parent_body": parent or "world", "child_body": name}
        if joint.get("axis"):
            item["axis_xyz"] = [float(v) for v in joint.get("axis").split()]
        if joint.get("range"):
            item["limits"] = {"position_rad": [float(v) for v in joint.get("range").split()]}
        if joint.get("actuatorfrcrange"):
            item.setdefault("limits", {})["effort_nm"] = max(
                abs(float(v)) for v in joint.get("actuatorfrcrange").split()
            )
        if joint_name in actuators:
            item["default_position_rad"] = float(joint.get("ref", "0"))
        joint_records[joint_name] = item
    return body_records, joint_records, site_records


def _parent_body(root: ET.Element, target: ET.Element) -> str | None:
    for body in root.iter("body"):
        if target in body.findall("body"):
            return body.get("name")
    return None


def _model_body_names() -> set[str]:
    return {body.get("name") for body in ET.parse(MJCF_PATH).getroot().iter("body")}


def _model_joint_names() -> set[str]:
    return {joint.get("name") for joint in ET.parse(MJCF_PATH).getroot().iter("joint")}


def _model_equality_names() -> set[str]:
    root = ET.parse(MJCF_PATH).getroot()
    return {item.get("name") for item in root.findall("./equality/*")}


def _numeric_equal(left: object, right: object) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_numeric_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_numeric_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-9)
    return left == right
