from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET_SOURCE = ROOT / "source" / "parallel_asset"


def test_model_resources_resolve_from_package_outside_repository(tmp_path: Path) -> None:
    code = """
from parallel_asset.resources import get_asset_path
import xml.etree.ElementTree as ET

urdf = get_asset_path('description/urdf/robot.urdf')
mjcf = get_asset_path('description/mjcf/xpang_urdf_aligned.xml')
assert urdf.is_file()
assert mjcf.is_file()
for mesh in ET.parse(urdf).iter('mesh'):
    filename = mesh.attrib['filename']
    assert filename.startswith('package://URDF/meshes/')
    assert get_asset_path('description/urdf/meshes/' + filename.rsplit('/', 1)[-1]).is_file()
for mesh in ET.parse(mjcf).findall('./asset/mesh'):
    assert (mjcf.parent / mesh.attrib['file']).is_file()
"""
    environment = os.environ.copy()
    current = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ASSET_SOURCE), current)))

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
