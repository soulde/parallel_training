"""Keep MJCF spherical-joint axes compatible with the PhysX tensor backend."""

import xml.etree.ElementTree as ET

from parallel_asset.resources import get_asset_path

MJCF = get_asset_path("description/mjcf/xpang_urdf_aligned.xml")


def test_rod_ball_joints_use_physx_supported_x_axis():
    root = ET.parse(MJCF).getroot()
    joints = root.findall(".//joint[@type='ball']")

    assert len(joints) == 4
    assert {joint.get("name") for joint in joints} == {
        "left_ankle_rod_a_joint",
        "left_ankle_rod_b_joint",
        "right_ankle_rod_a_joint",
        "right_ankle_rod_b_joint",
    }
    assert all(joint.get("axis") == "1 0 0" for joint in joints)
