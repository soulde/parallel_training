"""Checks that robot assets use simplified, parseable collision geometry."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).parents[1]
URDF = ROOT / "src/parallel_training/assets/data/urdf/robot.urdf"
MJCF = ROOT / "src/parallel_training/assets/data/mjcf/xpang_urdf_aligned.xml"


def test_urdf_collisions_are_primitives_for_every_mesh_link():
    root = ET.parse(URDF).getroot()
    mesh_links = [link for link in root.findall("link") if link.find("visual/geometry/mesh") is not None]

    assert len(mesh_links) == 13
    for link in mesh_links:
        collisions = link.findall("collision")
        assert collisions, link.get("name")
        assert all(c.find("geometry/mesh") is None for c in collisions), link.get("name")
        assert all(c.find("geometry/box") is not None for c in collisions), link.get("name")


def test_mjcf_has_primitive_collision_for_every_visual_mesh_body():
    root = ET.parse(MJCF).getroot()
    for body in root.findall(".//body"):
        visual_meshes = [g for g in body.findall("geom") if g.get("type") == "mesh"]
        if not visual_meshes:
            continue
        collisions = [
            g
            for g in body.findall("geom")
            if g.get("contype") == "1" and g.get("conaffinity") == "1"
        ]
        assert collisions, body.get("name")
        assert all(g.get("type") in {"box", "capsule", "cylinder", "sphere"} for g in collisions), body.get("name")

