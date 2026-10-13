from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = ROOT / "source" / "parallel_asset"
sys.path.insert(0, str(ASSET_ROOT))


def test_asset_package_owns_canonical_joint_contract() -> None:
    from parallel_asset.joints import (
        AMP_JOINT_NAMES,
        DIRECT_JOINT_NAMES,
        MOTOR_CONTROL_JOINT_NAMES,
        MOTOR_JOINT_NAMES,
        PASSIVE_ANKLE_JOINT_NAMES,
        ROD_JOINT_NAMES,
    )

    assert DIRECT_JOINT_NAMES == (
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
    )
    assert MOTOR_JOINT_NAMES == (
        "left_ankle_rocker_a_joint",
        "left_ankle_rocker_b_joint",
        "right_ankle_rocker_a_joint",
        "right_ankle_rocker_b_joint",
    )
    assert MOTOR_CONTROL_JOINT_NAMES == DIRECT_JOINT_NAMES + MOTOR_JOINT_NAMES
    assert len(AMP_JOINT_NAMES) == 12
    assert PASSIVE_ANKLE_JOINT_NAMES == (
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    )
    assert len(ROD_JOINT_NAMES) == 4


def test_asset_python_modules_do_not_import_training_or_task_code() -> None:
    forbidden = ("parallel_training",)

    for path in (ASSET_ROOT / "parallel_asset").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            assert not any(name == prefix or name.startswith(f"{prefix}.") for name in modules for prefix in forbidden), (
                f"{path} imports a training-layer module: {modules}"
            )
