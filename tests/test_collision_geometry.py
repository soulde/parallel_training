"""Checks that robot assets use simplified, parseable collision geometry."""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import mujoco

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_collision_geometry import _quat_from_euler  # noqa: E402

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


def test_mjcf_collision_boxes_follow_visual_meshes():
    root = ET.parse(MJCF).getroot()
    bodies = [body for body in root.findall(".//body") if body.find("geom[@type='mesh']") is not None]
    for body in bodies:
        collisions = [geom for geom in body.findall("geom") if geom.get("contype") == "1"]
        assert collisions, body.get("name")
        assert all(geom.get("type") in {"box", "cylinder"} for geom in collisions), body.get("name")


def test_mjcf_structural_refinements_use_current_box_frame():
    root = ET.parse(MJCF).getroot()
    pelvis = root.find(".//body[@name='pelvis']")
    hip_yaw = root.find(".//body[@name='right_hip_yaw_link']")
    knee = root.find(".//body[@name='right_knee_link']")
    foot = root.find(".//body[@name='right_ankle_roll_link']")

    assert [g.get("type") for g in pelvis.findall("geom") if g.get("contype") == "1"] == ["box", "cylinder"]
    assert sorted(g.get("type") for g in hip_yaw.findall("geom") if g.get("contype") == "1") == [
        "box",
        "cylinder",
        "cylinder",
    ]
    assert float(knee.find("geom[@name='right_knee_link_refined_collision']").get("size").split()[2]) < 0.0371
    assert all(
        float(geom.get("size").split()[2]) < 0.0426 for geom in foot.findall("geom") if geom.get("contype") == "1"
    )


def test_refined_collisions_have_expected_world_layout():
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def center(name: str):
        return data.geom_xpos[model.geom(name).id]

    def axis(name: str):
        return data.geom_xmat[model.geom(name).id].reshape(3, 3)[:, 2]

    pelvis_box = center("pelvis_refined_box_collision")
    pelvis_cylinder = center("pelvis_refined_cylinder_collision")
    assert pelvis_cylinder[2] < pelvis_box[2]
    assert abs(axis("pelvis_refined_cylinder_collision")[1]) > 0.95

    for side in ("left", "right"):
        hip_pitch = model.geom(f"{side}_hip_pitch_refined_collision")
        assert hip_pitch.type == mujoco.mjtGeom.mjGEOM_CYLINDER
        assert abs(axis(hip_pitch.name)[1]) > 0.95

        top = f"{side}_hip_yaw_refined_top_cylinder"
        middle = f"{side}_hip_yaw_refined_box"
        bottom = f"{side}_hip_yaw_refined_bottom_cylinder"
        assert center(top)[2] > center(middle)[2] > center(bottom)[2]
        assert abs(axis(top)[2]) > 0.95
        assert abs(axis(bottom)[1]) > 0.95
        assert model.geom(middle).size[1] > 0.044


def test_euler_to_quat_matches_mujoco_xyz_convention():
    quat = _quat_from_euler([-1.5694676, 0, -math.pi / 2])

    assert quat == pytest.approx((0.500332078, -0.499667715, -0.499667701, -0.500332065), abs=1e-8)
