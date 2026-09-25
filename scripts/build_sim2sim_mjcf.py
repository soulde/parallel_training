"""Generate the standalone MuJoCo model used by ``sim2sim``.

The source MJCF remains the Isaac Lab asset.  This copy deliberately owns its
visual/collision defaults and adds only primitive collision geometry.
"""

from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from generate_collision_geometry import COLLISION_SPECS, normalize_mjcf_rotations

ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "src/parallel_training/assets/data/mjcf/xpang_urdf_aligned.xml"
DEST_DIR = ROOT / "sim2sim"
DEST = DEST_DIR / "xpang_urdf_aligned.xml"
MESH_SOURCE = SOURCE.parent / "symmetric_meshes"
MESH_DEST = DEST_DIR / "symmetric_meshes"


COLLISION_GEOMETRY: dict[str, list[dict[str, str]]] = {
    "pelvis": [
        {
            "name": "pelvis_collision",
            "type": "box",
            "pos": "0.478237 0.321814 -0.079138",
            "size": "0.080167 0.21875 0.126106",
        }
    ],
    "left_hip_pitch_link": [
        {
            "name": "left_hip_pitch_collision",
            "type": "cylinder",
            "pos": "0 0 0.05",
            "size": "0.055 0.06",
            "euler": "0 90 0",
        }
    ],
    "right_hip_pitch_link": [
        {
            "name": "right_hip_pitch_collision",
            "type": "cylinder",
            "pos": "0 0 -0.05",
            "size": "0.055 0.06",
            "euler": "0 90 0",
        }
    ],
    "left_hip_roll_link": [
        {
            "name": "left_hip_roll_collision",
            "type": "cylinder",
            "pos": "0 0 -0.06",
            "size": "0.05 0.08",
            "euler": "0 90 0",
        }
    ],
    "right_hip_roll_link": [
        {
            "name": "right_hip_roll_collision",
            "type": "cylinder",
            "pos": "0 0 -0.06",
            "size": "0.05 0.08",
            "euler": "0 90 0",
        }
    ],
    "left_hip_yaw_link": [
        {"name": "left_hip_yaw_collision", "type": "box", "pos": "0 0 -0.12", "size": "0.06 0.06 0.13"}
    ],
    "right_hip_yaw_link": [
        {"name": "right_hip_yaw_collision", "type": "box", "pos": "0 0 -0.12", "size": "0.06 0.06 0.13"}
    ],
    "left_knee_link": [
        {"name": "left_knee_collision", "type": "box", "pos": "0 0.10 -0.12", "size": "0.055 0.10 0.055"}
    ],
    "right_knee_link": [
        {"name": "right_knee_collision", "type": "box", "pos": "0 0.10 -0.12", "size": "0.055 0.10 0.055"}
    ],
    "left_ankle_rocker_a_link": [
        {
            "name": "left_ankle_rocker_a_collision",
            "type": "cylinder",
            "pos": "0 0.03 0",
            "size": "0.022 0.07",
            "euler": "90 0 0",
        }
    ],
    "right_ankle_rocker_a_link": [
        {
            "name": "right_ankle_rocker_a_collision",
            "type": "cylinder",
            "pos": "0 0.03 0",
            "size": "0.022 0.07",
            "euler": "90 0 0",
        }
    ],
    "left_ankle_rocker_b_link": [
        {
            "name": "left_ankle_rocker_b_collision",
            "type": "cylinder",
            "pos": "0 0.03 0",
            "size": "0.022 0.07",
            "euler": "90 0 0",
        }
    ],
    "right_ankle_rocker_b_link": [
        {
            "name": "right_ankle_rocker_b_collision",
            "type": "cylinder",
            "pos": "0 0.03 0",
            "size": "0.022 0.07",
            "euler": "90 0 0",
        }
    ],
    "left_ankle_rod_a_link": [
        {
            "name": "left_ankle_rod_a_collision",
            "type": "cylinder",
            "pos": "0 0.09 0",
            "size": "0.012 0.09",
            "euler": "90 0 0",
        }
    ],
    "right_ankle_rod_a_link": [
        {
            "name": "right_ankle_rod_a_collision",
            "type": "cylinder",
            "pos": "0 0.09 0",
            "size": "0.012 0.09",
            "euler": "90 0 0",
        }
    ],
    "left_ankle_rod_b_link": [
        {
            "name": "left_ankle_rod_b_collision",
            "type": "cylinder",
            "pos": "0 0.06 0",
            "size": "0.012 0.06",
            "euler": "90 0 0",
        }
    ],
    "right_ankle_rod_b_link": [
        {
            "name": "right_ankle_rod_b_collision",
            "type": "cylinder",
            "pos": "0 0.06 0",
            "size": "0.012 0.06",
            "euler": "90 0 0",
        }
    ],
    "left_ankle_pitch_link": [
        {"name": "left_ankle_pitch_collision", "type": "box", "pos": "0 0 0", "size": "0.04 0.04 0.035"}
    ],
    "right_ankle_pitch_link": [
        {"name": "right_ankle_pitch_collision", "type": "box", "pos": "0 0 0", "size": "0.04 0.04 0.035"}
    ],
    "left_ankle_roll_link": [
        {"name": "left_ankle_roll_collision_front", "type": "box", "pos": "-0.04 0 -0.055", "size": "0.055 0.05 0.015"},
        {"name": "left_ankle_roll_collision_rear", "type": "box", "pos": "0.07 0 -0.055", "size": "0.055 0.05 0.015"},
    ],
    "right_ankle_roll_link": [
        {
            "name": "right_ankle_roll_collision_front",
            "type": "box",
            "pos": "-0.04 0 -0.055",
            "size": "0.055 0.05 0.015",
        },
        {"name": "right_ankle_roll_collision_rear", "type": "box", "pos": "0.07 0 -0.055", "size": "0.055 0.05 0.015"},
    ],
}


def build() -> Path:
    root = ET.parse(SOURCE).getroot()
    root.set("model", "xpang_urdf_aligned_sim2sim")

    defaults = root.find("default")
    if defaults is not None:
        root.remove(defaults)
    main = ET.Element("default")
    ET.SubElement(main, "geom", {"contype": "0", "conaffinity": "0"})
    visual = ET.SubElement(main, "default", {"class": "visual"})
    ET.SubElement(visual, "geom", {"contype": "0", "conaffinity": "0", "group": "1"})
    collision = ET.SubElement(main, "default", {"class": "collision"})
    ET.SubElement(
        collision,
        "geom",
        {
            "contype": "1",
            "conaffinity": "1",
            "density": "0",
            "friction": "1.0 0.005 0.0001",
            "group": "3",
        },
    )
    compiler = root.find("compiler")
    root.insert(list(root).index(compiler) + 1 if compiler is not None else 0, main)

    pelvis = root.find("./worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise ValueError("pelvis body missing")
    ET.SubElement(pelvis, "joint", {"name": "root", "type": "free"})

    for body in root.findall(".//body"):
        body_name = body.get("name")
        for geom in list(body.findall("geom")):
            if geom.get("type") == "mesh":
                geom.set("class", "visual")
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
                geom.set("group", "1")
            elif geom.get("name", "").endswith("_collision") or "_collision_" in geom.get("name", ""):
                body.remove(geom)
        for spec in COLLISION_SPECS.get(body_name, []):
            attrs = {key: value for key, value in spec.items() if key != "name"}
            if "euler" in attrs:
                attrs["euler"] = " ".join(f"{math.radians(float(value)):.9g}" for value in attrs["euler"].split())
            attrs["class"] = "collision"
            body.append(ET.Element("geom", {"name": spec["name"], **attrs}))

    normalize_mjcf_rotations(root)
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copytree(MESH_SOURCE, MESH_DEST, dirs_exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(DEST, encoding="utf-8", xml_declaration=True)
    return DEST


if __name__ == "__main__":
    print(build())
