"""Regenerate primitive collision shapes from the current URDF and MJCF meshes.

Each primitive is authored in the visual mesh's local frame, then transformed by
that visual's origin. This keeps collision placement tied to the repaired model
frames instead of relying on stale link-frame coordinates.
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from parallel_asset.resources import get_asset_path

ROOT = Path(__file__).parents[1]
URDF = get_asset_path("description/urdf/robot.urdf")
URDF_MESHES = URDF.parent / "meshes"
MJCF = get_asset_path("description/mjcf/xpang_urdf_aligned.xml")
MJCF_MESHES = MJCF.parent / "symmetric_meshes"
CONTACT = {"contype": "1", "conaffinity": "1", "density": "0", "friction": "1 0.005 0.0001", "group": "3"}
Vec = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # w, x, y, z


@dataclass(frozen=True)
class Shape:
    kind: str
    center: Vec
    size: tuple[float, ...]  # box half-sizes, or cylinder radius and half-length
    rotation: Quat = (1.0, 0.0, 0.0, 0.0)
    suffix: str = ""


def _nums(raw: str | None, n: int, default: float = 0.0) -> tuple[float, ...]:
    values = tuple(float(x) for x in raw.split()) if raw else (default,) * n
    if len(values) != n:
        raise ValueError(f"expected {n} values, got {raw!r}")
    return values


def _stl_vertices(path: Path) -> list[Vec]:
    data = path.read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if 84 + count * 50 == len(data):
            return [struct.unpack_from("<3f", data, offset + vertex_offset)
                    for offset in range(84, len(data), 50)
                    for vertex_offset in (12, 24, 36)]
    text = data.decode("utf-8", errors="ignore")
    return [tuple(map(float, row)) for row in re.findall(r"vertex\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)", text)]


def mesh_bounds(path: Path, scale: Vec) -> tuple[Vec, Vec]:
    vertices = _stl_vertices(path)
    if not vertices:
        raise ValueError(f"mesh has no vertices: {path}")
    lo = tuple(min(v[i] for v in vertices) * scale[i] for i in range(3))
    hi = tuple(max(v[i] for v in vertices) * scale[i] for i in range(3))
    return tuple((lo[i] + hi[i]) / 2 for i in range(3)), tuple(max(hi[i] - lo[i], 1e-6) for i in range(3))


def _qmul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
            aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw)


def _q_euler_xyz(rpy: Vec) -> Quat:
    x, y, z = (v / 2 for v in rpy)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return (cx*cy*cz+sx*sy*sz, sx*cy*cz-cx*sy*sz,
            cx*sy*cz-sx*cy*sz, cx*cy*sz-sx*sy*cz)


def _q_rotate(q: Quat, v: Vec) -> Vec:
    w, x, y, z = q
    return ((1-2*(y*y+z*z))*v[0]+2*(x*y-z*w)*v[1]+2*(x*z+y*w)*v[2],
            2*(x*y+z*w)*v[0]+(1-2*(x*x+z*z))*v[1]+2*(y*z-x*w)*v[2],
            2*(x*z-y*w)*v[0]+2*(y*z+x*w)*v[1]+(1-2*(x*x+y*y))*v[2])


def _q_axis(axis: int, angle: float) -> Quat:
    s, c = math.sin(angle / 2), math.cos(angle / 2)
    v = [0.0, 0.0, 0.0]
    v[axis] = s
    return (c, *v)


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(f"{v:.9g}" for v in values)


def _axis_rotation(axis: int) -> Quat:
    # MuJoCo and URDF cylinders use local Z as their symmetry axis.
    return (1, 0, 0, 0) if axis == 2 else (_q_axis(0, -math.pi/2) if axis == 1 else _q_axis(1, math.pi/2))


def _shapes(name: str, center: Vec, ext: Vec, visual_q: Quat) -> list[Shape]:
    """Return conservative link-frame-independent primitives in mesh coordinates."""
    half = tuple(e / 2 for e in ext)
    if name == "pelvis":
        axis = max(range(3), key=lambda i: ext[i])
        transverse = [i for i in range(3) if i != axis]
        box_half = tuple(h * (0.62 if i == axis else 0.96) for i, h in enumerate(half))
        up = _q_rotate(visual_q, tuple(1.0 if i == axis else 0.0 for i in range(3)))
        lower_sign = -1.0 if up[2] >= 0 else 1.0
        cyl_len = half[axis] * 0.30
        cyl_center_list = list(center)
        cyl_center_list[axis] += lower_sign * half[axis] * 0.68
        cyl = Shape("cylinder", tuple(cyl_center_list), (min(ext[i] for i in transverse)*0.41, cyl_len),
                    _axis_rotation(axis), "lower")
        box = Shape("box", center, box_half, suffix="body")
        return [box, cyl]
    if name.endswith("_hip_pitch_link"):
        axis = max(range(3), key=lambda i: ext[i])
        radius = min(ext[i] for i in range(3) if i != axis) * 0.46
        return [Shape("cylinder", center, (radius, half[axis]*0.88), _axis_rotation(axis))]
    if name.endswith("_hip_yaw_link"):
        axis = max(range(3), key=lambda i: ext[i])
        radius = min(ext[i] for i in range(3) if i != axis) * 0.43
        orientation = _axis_rotation(axis)
        up = _q_rotate(visual_q, tuple(1.0 if i == axis else 0.0 for i in range(3)))
        top_sign = 1.0 if up[2] >= 0 else -1.0
        centers = []
        for label, fraction in (("top", 0.68 * top_sign), ("bottom", -0.68 * top_sign)):
            p = list(center)
            p[axis] += half[axis] * fraction
            centers.append(Shape("cylinder", tuple(p), (radius, half[axis]*0.24), orientation, label))
        box_half = tuple(h * (0.76 if i == axis else 0.78) for i, h in enumerate(half))
        centers.insert(1, Shape("box", center, box_half, suffix="middle"))
        return centers
    if name.endswith("_knee_link"):
        short = min(range(3), key=lambda i: ext[i])
        box_half = tuple(h * (0.62 if i == short else 0.88) for i, h in enumerate(half))
        return [Shape("box", center, box_half)]
    if name.endswith("_ankle_roll_link") or name == "right_ankle_roll_link":
        # A thin sole follows the mesh's thinnest dimension.
        thin = min(range(3), key=lambda i: ext[i])
        box_half = tuple(h * (0.48 if i == thin else 0.92) for i, h in enumerate(half))
        return [Shape("box", center, box_half)]
    return [Shape("box", center, tuple(h * 0.90 for h in half))]


def _user_adjustments(name: str, shape: Shape) -> tuple[Vec, Quat, float]:
    """Link-frame offsets/rotations requested for the current collision pass."""
    offset = (0.0, 0.0, 0.0)
    rotation: Quat = (1.0, 0.0, 0.0, 0.0)
    radius_delta = 0.0
    if name == "pelvis" and shape.suffix == "body":
        offset = (0.0, 0.0, 0.020)  # lift pelvis box by 20 mm
    elif name == "pelvis" and shape.kind == "cylinder":
        rotation = _q_axis(0, math.pi / 2)  # rotate around link X
    elif name.endswith("_hip_pitch_link") and shape.kind == "cylinder":
        rotation = _q_axis(2, math.pi / 2)  # rotate around link Z
    elif name.endswith("_hip_yaw_link") and shape.suffix == "top":
        offset = (0.0, 0.0, 0.020)  # move the first cylinder up by 20 mm
        radius_delta = 0.002
    elif name.endswith("_hip_yaw_link") and shape.suffix == "bottom":
        rotation = _q_axis(0, math.pi / 2)  # rotate the second cylinder around link X
    elif name.endswith("_knee_link") or name.endswith("_ankle_roll_link"):
        offset = (0.0, 0.0, -0.020)  # lower both collision bodies by 20 mm
    return offset, rotation, radius_delta


def _rpy_from_quat(q: Quat) -> Vec:
    w, x, y, z = q
    roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    sin_pitch = max(-1.0, min(1.0, 2*(w*y-z*x)))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return roll, pitch, yaw


def update_urdf(path: Path, meshes: Path) -> None:
    root = ET.parse(path).getroot()
    for link in root.findall("link"):
        visual = link.find("visual")
        mesh = visual.find("geometry/mesh") if visual is not None else None
        if mesh is None:
            continue
        mesh_path = meshes / Path(mesh.get("filename", "")).name
        scale = _nums(mesh.get("scale"), 3, 1.0)
        center, ext = mesh_bounds(mesh_path, scale)  # type: ignore[arg-type]
        origin = visual.find("origin")
        xyz = _nums(origin.get("xyz") if origin is not None else None, 3)
        rpy = _nums(origin.get("rpy") if origin is not None else None, 3)
        visual_q = _q_euler_xyz(rpy)  # type: ignore[arg-type]
        for old in list(link.findall("collision")):
            link.remove(old)
        for i, shape in enumerate(_shapes(link.get("name", ""), center, ext, visual_q)):
            adjust, extra_q, radius_delta = _user_adjustments(link.get("name", ""), shape)
            pos_delta = _q_rotate(visual_q, shape.center)
            q = _qmul(extra_q, _qmul(visual_q, shape.rotation))
            collision = ET.SubElement(link, "collision", {"name": f"{link.get('name')}_collision_{i+1}"})
            ET.SubElement(collision, "origin", {
                "xyz": _fmt(tuple(xyz[j] + pos_delta[j] + adjust[j] for j in range(3))),
                "rpy": _fmt(_rpy_from_quat(q)),
            })
            geometry = ET.SubElement(collision, "geometry")
            if shape.kind == "box":
                ET.SubElement(geometry, "box", {"size": _fmt(tuple(2*v for v in shape.size))})
            else:
                ET.SubElement(
                    geometry,
                    "cylinder",
                    {"radius": _fmt((shape.size[0] + radius_delta,)), "length": _fmt((2 * shape.size[1],))},
                )
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def update_mjcf(path: Path, meshes: Path) -> None:
    root = ET.parse(path).getroot()
    assets = {a.get("name"): a for a in root.findall("./asset/mesh")}
    for body in root.findall(".//body"):
        visuals = [g for g in body.findall("geom") if g.get("type") == "mesh"]
        if not visuals:
            continue
        for geom in list(body.findall("geom")):
            geom_name = geom.get("name", "")
            if geom.get("contype") == "1" or geom_name.endswith("_collision") or "_collision_" in geom_name:
                body.remove(geom)
        for visual in visuals:
            asset = assets.get(visual.get("mesh"))
            if asset is None:
                raise ValueError(f"missing MJCF mesh asset {visual.get('mesh')!r}")
            mesh_path = meshes / Path(asset.get("file", "")).name
            scale = _nums(asset.get("scale"), 3, 1.0)
            center, ext = mesh_bounds(mesh_path, scale)  # type: ignore[arg-type]
            if visual.get("quat"):
                visual_q = _nums(visual.get("quat"), 4, 0.0)
            else:
                visual_q = _q_euler_xyz(_nums(visual.get("euler"), 3))
            visual_q = tuple(visual_q)  # type: ignore[assignment]
            visual_pos = _nums(visual.get("pos"), 3)
            base = visual.get("name", "mesh").removesuffix("_mesh")
            for i, shape in enumerate(_shapes(body.get("name", ""), center, ext, visual_q)):
                adjust, extra_q, radius_delta = _user_adjustments(body.get("name", ""), shape)
                offset = _q_rotate(visual_q, shape.center)  # type: ignore[arg-type]
                pos = tuple(visual_pos[j] + offset[j] + adjust[j] for j in range(3))
                quat = _qmul(extra_q, _qmul(visual_q, shape.rotation))  # type: ignore[arg-type]
                size = (shape.size[0] + radius_delta, *shape.size[1:]) if shape.kind == "cylinder" else shape.size
                attrs = {"name": f"{base}_collision_{i+1}", "type": shape.kind,
                         "pos": _fmt(pos), "size": _fmt(size), "quat": _fmt(quat), **CONTACT}
                body.append(ET.Element("geom", attrs))
    for element in root.iter():
        if element.get("euler") is not None:
            element.set("quat", _fmt(_q_euler_xyz(_nums(element.get("euler"), 3))))
            del element.attrib["euler"]
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("eulerseq", None)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument("--urdf-meshes", type=Path, default=URDF_MESHES)
    parser.add_argument("--mjcf", type=Path, default=MJCF)
    parser.add_argument("--mjcf-meshes", type=Path, default=MJCF_MESHES)
    args = parser.parse_args()
    update_urdf(args.urdf, args.urdf_meshes)
    update_mjcf(args.mjcf, args.mjcf_meshes)


if __name__ == "__main__":
    main()
