"""Utilities for named, non-rigid MJCF sites used as task markers."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class BodySite:
    """An MJCF site expressed in its owning body's local frame."""

    name: str
    body_name: str
    pos: tuple[float, float, float]


def load_body_sites(mjcf_path: str | Path, site_names: Iterable[str]) -> dict[str, BodySite]:
    """Load named body-local site positions from an MJCF file."""
    requested = tuple(site_names)
    if len(set(requested)) != len(requested):
        raise ValueError("site_names must not contain duplicates")

    root = ET.parse(mjcf_path).getroot()
    found: dict[str, BodySite] = {}

    def visit_body(body: ET.Element) -> None:
        body_name = body.get("name")
        if not body_name:
            raise ValueError("Every body containing task sites must have a name")
        for site in body.findall("site"):
            name = site.get("name")
            if name in requested:
                if name in found:
                    raise ValueError(f"MJCF site {name!r} is not unique")
                position = tuple(float(value) for value in site.get("pos", "0 0 0").split())
                if len(position) != 3:
                    raise ValueError(f"MJCF site {name!r} must have a 3D pos")
                found[name] = BodySite(name=name, body_name=body_name, pos=position)
        for child in body.findall("body"):
            visit_body(child)

    for body in root.findall("./worldbody/body"):
        visit_body(body)

    missing = set(requested) - found.keys()
    if missing:
        raise ValueError(f"MJCF sites not found: {sorted(missing)}")
    return {name: found[name] for name in requested}


def _quat_xyzw_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    x, y, z, w = quaternion.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def site_positions_in_root_frame(
    parent_pos_w: torch.Tensor,
    parent_quat_xyzw: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_quat_xyzw: torch.Tensor,
    site_pos_in_parent: torch.Tensor,
) -> torch.Tensor:
    """Transform a batch of body-local site points into the articulation root frame."""
    parent_rotation = _quat_xyzw_to_matrix(parent_quat_xyzw)
    site_offset_w = torch.einsum("nkij,kj->nki", parent_rotation, site_pos_in_parent)
    site_pos_w = parent_pos_w + site_offset_w
    root_rotation = _quat_xyzw_to_matrix(root_quat_xyzw)
    return torch.einsum("nij,nki->nkj", root_rotation, site_pos_w - root_pos_w[:, None, :])
