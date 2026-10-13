from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "parallel_asset"))


def test_load_deploy_describes_motor_amp_interface() -> None:
    from parallel_asset.deploy import load_deploy
    from parallel_asset.joints import MOTOR_CONTROL_JOINT_NAMES

    deploy = load_deploy("deploy/amp_motor_flat/deploy.json")
    assert deploy["task"]["gym_id"] == "ParallelTraining-Amp-Parallel-Motor-Flat"
    assert deploy["profile"] == "description/profile.json"
    assert deploy["model"] == "description/mjcf/xpang_urdf_aligned.xml"
    assert deploy["actions"]["motor_position"]["joints"] == list(MOTOR_CONTROL_JOINT_NAMES)
    assert deploy["actions"]["motor_position"]["dim"] == [12]
    assert deploy["observations"]["policy_joint_pos"]["dim"] == [12]
    assert deploy["observations"]["amp_features"]["dim"] == [36]
    assert deploy["step_dt"] == pytest.approx(0.02)
    assert deploy["task"]["command_ranges"] == {
        "lin_vel_x": [-1.0, 2.0],
        "lin_vel_y": [-0.5, 0.5],
        "ang_vel_z": [-1.0, 1.0],
    }
    assert deploy["actuator"]["stiffness"] == [80.0] * 12
    assert deploy["actuator"]["damping"] == [2.5] * 12


def test_deploy_rejects_joint_order_or_gain_drift() -> None:
    from parallel_asset.deploy import load_deploy, validate_deploy

    deploy = deepcopy(load_deploy("deploy/amp_motor_flat/deploy.json"))
    deploy["actions"]["motor_position"]["joints"][0], deploy["actions"]["motor_position"]["joints"][1] = (
        deploy["actions"]["motor_position"]["joints"][1],
        deploy["actions"]["motor_position"]["joints"][0],
    )
    with pytest.raises(ValueError, match="motor_position action"):
        validate_deploy(deploy)

    deploy = load_deploy("deploy/amp_motor_flat/deploy.json")
    deploy["actuator"]["stiffness"][0] = 81.0
    with pytest.raises(ValueError, match="stiffness"):
        validate_deploy(deploy)


def test_deploy_schema_is_draft7_and_rejects_invalid_step() -> None:
    from parallel_asset.resources import get_asset_path

    schema = json.loads(get_asset_path("deploy/schemas/deploy.schema.json").read_text())
    deploy = json.loads(get_asset_path("deploy/amp_motor_flat/deploy.json").read_text())
    assert Draft7Validator(schema).is_valid(deploy)
    deploy["step_dt"] = 0
    assert not Draft7Validator(schema).is_valid(deploy)
