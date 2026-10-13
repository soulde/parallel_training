from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "parallel_asset"))


def test_load_profile_validates_closed_chain_robot_contract() -> None:
    from parallel_asset.joints import MOTOR_CONTROL_JOINT_NAMES
    from parallel_asset.profile import load_profile

    profile = load_profile()

    assert profile["schema_version"] == 2
    assert profile["joint_order"] == list(MOTOR_CONTROL_JOINT_NAMES)
    assert "left_ankle_rod_a_joint" in profile["joints"]
    assert profile["joints"]["left_ankle_rod_a_joint"]["type"] == "ball"
    assert profile["root_body"] == "pelvis"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p["joint_order"].__setitem__(0, p["joint_order"][1]), "joint_order"),
        (lambda p: p["joint_order"].__setitem__(0, "left_ankle_pitch_joint"), "joint_order"),
        (
            lambda p: p["joints"]["left_hip_pitch_joint"].__setitem__("parent_body", "missing_body"),
            "parent_body",
        ),
        (lambda p: p["body_sites"].__setitem__("left_toe", "missing_body"), "body_sites"),
        (lambda p: p["bodies"]["left_hip_pitch_link"].__setitem__("parent_joint", "missing_joint"), "parent_joint"),
    ],
)
def test_validate_profile_rejects_inconsistent_contract_fields(mutate, message: str) -> None:
    from parallel_asset.profile import load_profile, validate_profile

    profile = deepcopy(load_profile())
    mutate(profile)

    with pytest.raises(ValueError, match=message):
        validate_profile(profile)


def test_validate_profile_rejects_missing_closed_chain_equality(tmp_path: Path, monkeypatch) -> None:
    import parallel_asset.profile as profile_module
    from parallel_asset.profile import load_profile, validate_profile

    tree = ET.parse(profile_module.MJCF_PATH)
    equality = tree.getroot().find("equality")
    equality.remove(equality.find("connect"))
    broken_mjcf = tmp_path / "broken.xml"
    tree.write(broken_mjcf)
    monkeypatch.setattr(profile_module, "MJCF_PATH", broken_mjcf)

    with pytest.raises(ValueError, match="closure equality"):
        validate_profile(load_profile())
