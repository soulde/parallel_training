"""Checks that robot assets use simplified, parseable collision geometry."""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_collision_geometry import COLLISION_SPECS, _quat_from_euler  # noqa: E402

URDF = ROOT / "src/parallel_training/assets/data/urdf/robot.urdf"
MJCF = ROOT / "src/parallel_training/assets/data/mjcf/xpang_urdf_aligned.xml"
SIM2SIM_MJCF = ROOT / "sim2sim/xpang_urdf_aligned.xml"


def test_urdf_collisions_are_primitives_for_every_mesh_link():
    root = ET.parse(URDF).getroot()
    mesh_links = [link for link in root.findall("link") if link.find("visual/geometry/mesh") is not None]

    assert len(mesh_links) == 13
    for link in mesh_links:
        collisions = link.findall("collision")
        assert collisions, link.get("name")
        assert all(c.find("geometry/mesh") is None for c in collisions), link.get("name")
        assert all(c.find("geometry/box") is not None or c.find("geometry/cylinder") is not None for c in collisions), (
            link.get("name")
        )


def test_mjcf_has_primitive_collision_for_every_visual_mesh_body():
    root = ET.parse(MJCF).getroot()
    for body in root.findall(".//body"):
        visual_meshes = [g for g in body.findall("geom") if g.get("type") == "mesh"]
        if not visual_meshes:
            continue
        collisions = [g for g in body.findall("geom") if g.get("contype") == "1" and g.get("conaffinity") == "1"]
        assert collisions, body.get("name")
        assert all(g.get("type") in {"box", "capsule", "cylinder", "sphere"} for g in collisions), body.get("name")


def test_mjcf_uses_quaternions_for_all_rotations():
    for path in (MJCF, SIM2SIM_MJCF):
        root = ET.parse(path).getroot()

        assert root.find("compiler").get("eulerseq") is None
        assert not any(element.get("euler") is not None for element in root.iter())
        for element in root.iter():
            if element.get("quat") is not None:
                assert len(element.get("quat").split()) == 4


def test_right_hip_and_ankle_roll_use_dedicated_collision_primitives():
    root = ET.parse(MJCF).getroot()
    hip = root.find(".//body[@name='right_hip_roll_link']")
    ankle = root.find(".//body[@name='right_ankle_roll_link']")

    hip_collisions = [g for g in hip.findall("geom") if g.get("contype") == "1"]
    ankle_collisions = [g for g in ankle.findall("geom") if g.get("contype") == "1"]
    assert [(g.get("name"), g.get("type")) for g in hip_collisions] == [("right_hip_roll_collision", "cylinder")]
    assert [float(value) for value in hip_collisions[0].get("quat").split()] == pytest.approx(
        (0.707106781, 0, 0.707106781, 0), abs=1e-8
    )
    assert [
        float(value) for value in hip.find("geom[@name='right_hip_roll_link_mesh']").get("quat").split()
    ] == pytest.approx((0.500332078, -0.499667715, -0.499667701, -0.500332065), abs=1e-8)
    assert [(g.get("name"), g.get("type")) for g in ankle_collisions] == [
        ("right_ankle_roll_collision_front", "box"),
        ("right_ankle_roll_collision_rear", "box"),
    ]

    urdf = ET.parse(URDF).getroot()
    hip = urdf.find("link[@name='right_hip_roll_link']")
    ankle = urdf.find("link[@name='right_ankle_roll_link']")
    assert hip.find("collision/geometry/box") is not None
    assert len(ankle.findall("collision")) == 1
    assert ankle.find("collision/geometry/box") is not None


def test_euler_to_quat_matches_mujoco_xyz_convention():
    quat = _quat_from_euler([-1.5694676, 0, -math.pi / 2])

    assert quat == pytest.approx((0.500332078, -0.499667715, -0.499667701, -0.500332065), abs=1e-8)


def test_collision_specs_follow_structural_shapes():
    assert [spec["type"] for spec in COLLISION_SPECS["pelvis"]] == ["box", "cylinder"]
    assert [spec["type"] for spec in COLLISION_SPECS["right_hip_yaw_link"]] == ["cylinder", "box", "cylinder"]
    assert COLLISION_SPECS["right_knee_link"][0]["size"] == "0.050 0.10 0.035"
    assert all(spec["size"].endswith("0.010") for spec in COLLISION_SPECS["right_ankle_roll_link"])

    root = ET.parse(MJCF).getroot()
    pelvis = root.find(".//body[@name='pelvis']")
    hip_yaw = root.find(".//body[@name='right_hip_yaw_link']")
    assert [g.get("type") for g in pelvis.findall("geom") if g.get("contype") == "1"] == ["box", "cylinder"]
    assert [g.get("type") for g in hip_yaw.findall("geom") if g.get("contype") == "1"] == [
        "cylinder",
        "box",
        "cylinder",
    ]
