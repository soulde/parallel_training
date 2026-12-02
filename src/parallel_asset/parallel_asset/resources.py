"""Package-relative access to robot description resources."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path, PurePosixPath


def get_asset_path(relative_path: str) -> Path:
    """Return an existing filesystem path contained in this installed package."""
    resource_path = PurePosixPath(relative_path)
    if resource_path.is_absolute() or not resource_path.parts or ".." in resource_path.parts:
        raise ValueError(f"Asset path must be a package-relative path: {relative_path!r}")

    resource = files("parallel_asset").joinpath(*resource_path.parts)
    path = Path(str(resource))
    if not path.exists():
        raise FileNotFoundError(f"Packaged robot asset does not exist: {relative_path}")
    return path


URDF_PATH = get_asset_path("description/urdf/robot.urdf")
MJCF_PATH = get_asset_path("description/mjcf/xpang_urdf_aligned.xml")

PARALLEL_V2_MJCF_PATH = get_asset_path("description/mjcf/parallel_v2/mini_humanoid.xml")
