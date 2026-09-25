"""Replace mesh collisions with deterministic box approximations.

The generated primitives use the exact visual mesh bounds and the visual
transform, so the source URDF and MJCF remain aligned without depending on a
third-party mesh processing package.
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).parents[1]
URDF = ROOT / "src/parallel_training/assets/data/urdf/robot.urdf"
URDF_MESHES = URDF.parent / "meshes"
MJCF = ROOT / "src/parallel_training/assets/data/mjcf/xpang_urdf_aligned.xml"
MJCF_MESHES = MJCF.parent / "symmetric_meshes"


def _collision_specs() -> dict[str, list[dict[str, str]]]:
    specs: dict[str, list[dict[str, str]]] = {
        "pelvis": [
            {
                "name": "pelvis_collision",
                "type": "box",
                "pos": "0.478237 0.321814 -0.079138",
                "size": "0.080167 0.21875 0.100000",
            },
            {
                "name": "pelvis_cylinder_collision",
                "type": "cylinder",
                "pos": "0.478237 0.321814 -0.205000",
                "size": "0.080000 0.060000",
            },
        ],
    }
    for side in ("left", "right"):
        hip_pitch_z = "0.05" if side == "left" else "-0.05"
        specs.update(
            {
                f"{side}_hip_pitch_link": [
                    {
                        "name": f"{side}_hip_pitch_collision",
                        "type": "cylinder",
                        "pos": f"0 0 {hip_pitch_z}",
                        "size": "0.055 0.06",
                        "euler": f"0 {math.pi / 2:.9g} 0",
                    }
                ],
                f"{side}_hip_roll_link": [
                    {
                        "name": f"{side}_hip_roll_collision",
                        "type": "cylinder",
                        "pos": "0 0 -0.06",
                        "size": "0.05 0.08",
                        "euler": f"0 {math.pi / 2:.9g} 0",
                    }
                ],
                f"{side}_hip_yaw_link": [
                    {
                        "name": f"{side}_hip_yaw_collision_top",
                        "type": "cylinder",
                        "pos": "0 0 -0.050",
                        "size": "0.060 0.050",
                    },
                    {
                        "name": f"{side}_hip_yaw_collision_middle",
                        "type": "box",
                        "pos": "0 0 -0.120",
                        "size": "0.060 0.060 0.070",
                    },
                    {
                        "name": f"{side}_hip_yaw_collision_bottom",
                        "type": "cylinder",
                        "pos": "0 0 -0.190",
                        "size": "0.060 0.050",
                    },
                ],
                f"{side}_knee_link": [
                    {"name": f"{side}_knee_collision", "type": "box", "pos": "0 0.10 -0.12", "size": "0.050 0.10 0.035"}
                ],
                f"{side}_ankle_rocker_a_link": [
                    {
                        "name": f"{side}_ankle_rocker_a_collision",
                        "type": "cylinder",
                        "pos": "0 0.03 0",
                        "size": "0.022 0.07",
                        "euler": f"{math.pi / 2:.9g} 0 0",
                    }
                ],
                f"{side}_ankle_rocker_b_link": [
                    {
                        "name": f"{side}_ankle_rocker_b_collision",
                        "type": "cylinder",
                        "pos": "0 0.03 0",
                        "size": "0.022 0.07",
                        "euler": f"{math.pi / 2:.9g} 0 0",
                    }
                ],
                f"{side}_ankle_rod_a_link": [
                    {
                        "name": f"{side}_ankle_rod_a_collision",
                        "type": "cylinder",
                        "pos": "0 0.09 0",
                        "size": "0.012 0.09",
                        "euler": f"{math.pi / 2:.9g} 0 0",
                    }
                ],
                f"{side}_ankle_rod_b_link": [
                    {
                        "name": f"{side}_ankle_rod_b_collision",
                        "type": "cylinder",
                        "pos": "0 0.06 0",
                        "size": "0.012 0.06",
                        "euler": f"{math.pi / 2:.9g} 0 0",
                    }
                ],
                f"{side}_ankle_pitch_link": [
                    {"name": f"{side}_ankle_pitch_collision", "type": "box", "pos": "0 0 0", "size": "0.04 0.04 0.035"}
                ],
                f"{side}_ankle_roll_link": [
                    {
                        "name": f"{side}_ankle_roll_collision_front",
                        "type": "box",
                        "pos": "-0.04 0 -0.055",
                        "size": "0.055 0.05 0.010",
                    },
                    {
                        "name": f"{side}_ankle_roll_collision_rear",
                        "type": "box",
                        "pos": "0.07 0 -0.055",
                        "size": "0.055 0.05 0.010",
                    },
                ],
            }
        )
    return specs


COLLISION_SPECS = _collision_specs()


def _stl_vertices(path: Path) -> list[tuple[float, float, float]]:
    data = path.read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + count * 50 == len(data):
            values: list[tuple[float, float, float]] = []
            for offset in range(84, len(data), 50):
                for vertex_offset in (12, 24, 36):
                    values.append(struct.unpack_from("<3f", data, offset + vertex_offset))
            return values
    text = data.decode("utf-8", errors="ignore")
    return [tuple(map(float, match)) for match in re.findall(r"vertex\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)", text)]


def mesh_bounds(path: Path, scale: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    vertices = _stl_vertices(path)
    if not vertices:
        raise ValueError(f"mesh has no vertices: {path}")
    mins = tuple(min(vertex[i] for vertex in vertices) * scale for i in range(3))
    maxs = tuple(max(vertex[i] for vertex in vertices) * scale for i in range(3))
    center = tuple((mins[i] + maxs[i]) / 2 for i in range(3))
    extents = tuple(max(maxs[i] - mins[i], 1e-6) for i in range(3))
    return center, extents


def _numbers(value: str | None, count: int, default: float = 0.0) -> list[float]:
    if not value:
        return [default] * count
    values = [float(part) for part in value.split()]
    if len(values) != count:
        raise ValueError(f"expected {count} numbers, got {value!r}")
    return values


def _rotation_xyz(angles: list[float]) -> tuple[tuple[float, float, float], ...]:
    x, y, z = angles
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    return (
        (cy * cz, -cy * sz, sy),
        (sx * sy * cz + cx * sz, -sx * sy * sz + cx * cz, -sx * cy),
        (-cx * sy * cz + sx * sz, cx * sy * sz + sx * cz, cx * cy),
    )


def _quat_from_euler(angles: list[float]) -> tuple[float, float, float, float]:
    half = [angle / 2 for angle in angles]
    cx, sx = math.cos(half[0]), math.sin(half[0])
    cy, sy = math.cos(half[1]), math.sin(half[1])
    cz, sz = math.cos(half[2]), math.sin(half[2])
    return (
        cx * cy * cz - sx * sy * sz,
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
    )


def _rotation_quat(quat: list[float]) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = quat
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _element_rotation(element: ET.Element) -> tuple[tuple[float, float, float], ...]:
    if element.get("quat") is not None:
        return _rotation_quat(_numbers(element.get("quat"), 4))
    return _rotation_xyz(_numbers(element.get("euler"), 3))


def _quat_multiply(first: tuple[float, ...], second: tuple[float, ...]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = first
    w2, x2, y2, z2 = second
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _add_collision(
    body: ET.Element,
    name: str,
    geom_type: str,
    pos: tuple[float, ...],
    size: tuple[float, ...],
    quat: tuple[float, ...],
) -> None:
    body.append(
        ET.Element(
            "geom",
            {
                "name": name,
                "type": geom_type,
                "pos": _format(pos),
                "size": _format(size),
                "quat": _format(quat),
                "contype": "1",
                "conaffinity": "1",
                "density": "0",
                "friction": "1.0 0.005 0.0001",
                "group": "3",
            },
        )
    )


def _current_box(body: ET.Element) -> tuple[ET.Element, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    geom = next(geom for geom in body.findall("geom") if geom.get("contype") == "1")
    pos = tuple(_numbers(geom.get("pos"), 3))
    size = tuple(_numbers(geom.get("size"), 3))
    quat = tuple(_numbers(geom.get("quat"), 4))
    return geom, pos, size, quat


def refine_mjcf_collisions(root: ET.Element) -> None:
    pelvis = root.find(".//body[@name='pelvis']")
    if pelvis is not None:
        old, center, half, quat = _current_box(pelvis)
        pelvis.remove(old)
        rotation = _rotation_quat(list(quat))
        axis = _rotate(rotation, (0, 1, 0))
        box_center = tuple(center[i] - axis[i] * half[1] * 0.22 for i in range(3))
        cylinder_center = tuple(center[i] + axis[i] * half[1] * 0.52 for i in range(3))
        _add_collision(
            pelvis,
            "pelvis_refined_box_collision",
            "box",
            box_center,
            (half[0], half[1] * 0.56, half[2]),
            quat,
        )
        _add_collision(
            pelvis,
            "pelvis_refined_cylinder_collision",
            "cylinder",
            cylinder_center,
            (min(half[0], half[2]) * 0.92, half[1] * 0.32),
            _quat_multiply(quat, _quat_from_euler([-math.pi / 2, 0, 0])),
        )

    for side in ("left", "right"):
        hip_yaw = root.find(f".//body[@name='{side}_hip_yaw_link']")
        if hip_yaw is None:
            continue
        old, center, half, quat = _current_box(hip_yaw)
        hip_yaw.remove(old)
        rotation = _rotation_quat(list(quat))
        axis = _rotate(rotation, (0, 1, 0))
        for name, offset in (("top", 0.58), ("bottom", -0.58)):
            cylinder_center = tuple(center[i] + axis[i] * half[1] * offset for i in range(3))
            _add_collision(
                hip_yaw,
                f"{side}_hip_yaw_refined_{name}_cylinder",
                "cylinder",
                cylinder_center,
                (min(half[0], half[2]) * 0.9, half[1] * 0.25),
                _quat_multiply(quat, _quat_from_euler([-math.pi / 2, 0, 0])),
            )
        _add_collision(
            hip_yaw,
            f"{side}_hip_yaw_refined_box",
            "box",
            center,
            (half[0], half[1] * 0.32, half[2]),
            quat,
        )

    for side in ("left", "right"):
        knee = root.find(f".//body[@name='{side}_knee_link']")
        if knee is None:
            continue
        old, center, half, quat = _current_box(knee)
        knee.remove(old)
        _add_collision(
            knee,
            f"{side}_knee_link_refined_collision",
            "box",
            center,
            (half[0] * 0.86, half[1], half[2] * 0.62),
            quat,
        )

    for body_name in ("left_ankle_roll_link", "right_ankle_roll_link"):
        foot = root.find(f".//body[@name='{body_name}']")
        if foot is None:
            continue
        old, center, half, quat = _current_box(foot)
        foot.remove(old)
        _add_collision(foot, f"{body_name}_refined_collision", "box", center, (half[0], half[1], half[2] * 0.5), quat)


def normalize_mjcf_rotations(root: ET.Element) -> None:
    for element in root.iter():
        euler = element.get("euler")
        if euler is None:
            continue
        element.set("quat", _format(_quat_from_euler(_numbers(euler, 3))))
        del element.attrib["euler"]
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("eulerseq", None)


def _rotate(
    rotation: tuple[tuple[float, float, float], ...], vector: tuple[float, float, float]
) -> tuple[float, float, float]:
    return tuple(sum(rotation[row][column] * vector[column] for column in range(3)) for row in range(3))


def _format(values: tuple[float, ...]) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def update_urdf(path: Path = URDF) -> None:
    root = ET.parse(path).getroot()
    for link in root.findall("link"):
        visual = link.find("visual")
        mesh = visual.find("geometry/mesh") if visual is not None else None
        if mesh is None:
            continue
        filename = mesh.get("filename", "").split("/")[-1]
        scale = _numbers(mesh.get("scale"), 3, 1.0)[0]
        center, extents = mesh_bounds(URDF_MESHES / filename, scale)
        origin = visual.find("origin")
        xyz = _numbers(origin.get("xyz") if origin is not None else None, 3)
        rpy = _numbers(origin.get("rpy") if origin is not None else None, 3)
        rotated_center = _rotate(_rotation_xyz(rpy), center)
        for existing in list(link.findall("collision")):
            link.remove(existing)
        collision = ET.SubElement(link, "collision")
        collision.set("name", f"{link.get('name')}_simplified_collision")
        ET.SubElement(
            collision,
            "origin",
            {
                "xyz": _format(tuple(xyz[i] + rotated_center[i] for i in range(3))),
                "rpy": _format(tuple(rpy)),
            },
        )
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "box", {"size": _format(extents)})
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _apply_collision_specs_to_urdf(root: ET.Element) -> None:
    for link_name, specs in COLLISION_SPECS.items():
        link = root.find(f"link[@name='{link_name}']")
        if link is None:
            continue
        for collision in list(link.findall("collision")):
            link.remove(collision)
        for spec in specs:
            collision = ET.SubElement(link, "collision", {"name": spec["name"]})
            ET.SubElement(collision, "origin", {"xyz": spec["pos"], "rpy": _format_urdf_rpy(spec)})
            geometry = ET.SubElement(collision, "geometry")
            if spec["type"] == "box":
                size = tuple(2 * float(value) for value in _numbers(spec["size"], 3))
                ET.SubElement(geometry, "box", {"size": _format(size)})
            elif spec["type"] == "cylinder":
                radius, half_length = _numbers(spec["size"], 2)
                ET.SubElement(
                    geometry, "cylinder", {"radius": _format((radius,)), "length": _format((2 * half_length,))}
                )


def _format_urdf_rpy(spec: dict[str, str]) -> str:
    return spec.get("euler", "0 0 0")


def update_mjcf(path: Path = MJCF) -> None:
    root = ET.parse(path).getroot()
    for body in root.findall(".//body"):
        visual_meshes = [geom for geom in body.findall("geom") if geom.get("type") == "mesh"]
        if not visual_meshes:
            continue
        for geom in list(body.findall("geom")):
            if geom.get("contype") == "1" or geom.get("name", "").endswith("_simplified_collision"):
                body.remove(geom)
        for visual in visual_meshes:
            name = f"{visual.get('name', 'mesh').removesuffix('_mesh')}_simplified_collision"
            mesh_name = visual.get("mesh")
            asset = root.find(f"./asset/mesh[@name='{mesh_name}']")
            if asset is None:
                raise ValueError(f"missing MJCF mesh asset: {mesh_name}")
            filename = asset.get("file", "").split("/")[-1]
            scale = _numbers(asset.get("scale"), 3, 1.0)[0]
            center, extents = mesh_bounds(MJCF_MESHES / filename, scale)
            rotation = _element_rotation(visual)
            pos = _numbers(visual.get("pos"), 3)
            rotated_center = _rotate(rotation, center)
            attrs = {
                "name": name,
                "type": "box",
                "pos": _format(tuple(pos[i] + rotated_center[i] for i in range(3))),
                "size": _format(tuple(extent / 2 for extent in extents)),
                "quat": _format(_numbers(visual.get("quat"), 4))
                if visual.get("quat") is not None
                else _format(_quat_from_euler(_numbers(visual.get("euler"), 3))),
                "contype": "1",
                "conaffinity": "1",
                "density": "0",
                "friction": "1.0 0.005 0.0001",
                "group": "3",
            }
            body.append(ET.Element("geom", attrs))
    refine_mjcf_collisions(root)
    normalize_mjcf_rotations(root)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _apply_collision_specs_to_mjcf(root: ET.Element) -> None:
    for body_name, specs in COLLISION_SPECS.items():
        body = root.find(f".//body[@name='{body_name}']")
        if body is None:
            continue
        for geom in list(body.findall("geom")):
            if geom.get("contype") == "1" or geom.get("name", "").endswith("_simplified_collision"):
                body.remove(geom)
        for spec in specs:
            attrs = {
                "name": spec["name"],
                "type": spec["type"],
                "pos": spec["pos"],
                "size": spec["size"],
                "quat": _format(_quat_from_euler(_numbers(spec.get("euler"), 3))) if spec.get("euler") else "1 0 0 0",
                "contype": "1",
                "conaffinity": "1",
                "density": "0",
                "friction": "1.0 0.005 0.0001",
                "group": "3",
            }
            body.append(ET.Element("geom", attrs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument("--mjcf", type=Path, default=MJCF)
    args = parser.parse_args()
    update_urdf(args.urdf)
    update_mjcf(args.mjcf)


if __name__ == "__main__":
    main()
