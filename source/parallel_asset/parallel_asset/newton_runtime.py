"""Register the schemas required by the standalone MJCF importer, before USD initialization."""

import sys
from pathlib import Path


def register_importer_schemas():
    from pxr import Plug, Usd

    if Usd.GetVersion() != (0, 25, 5):
        raise RuntimeError("Newton standalone importer requires USD 25.5; remove the Isaac Sim PYTHONPATH override")
    for pattern in (
        "isaacsim/extscache/omni.usd.schema.physx-*/plugins/*/resources/plugInfo.json",
        "mujoco_usd_converter/plugins/plugInfo.json",
        "newton_usd_schemas/plugInfo.json",
    ):
        for plugin in Path(sys.prefix).glob(f"lib/python*/site-packages/{pattern}"):
            Plug.Registry().RegisterPlugins(str(plugin))
    install_mjcf_ball_limits()


def install_mjcf_ball_limits():
    """Restore authored ball limits before Newton compiles its MuJoCo template.

    Newton currently emits unlimited balls and its USD importer drops their
    ranges. Keep both the compiled template and native property-update buffers
    aligned so subsequent randomization cannot erase the limits.
    """
    import math
    import xml.etree.ElementTree as ET
    from newton.solvers import SolverMuJoCo
    from .resources import MJCF_PATH

    if getattr(SolverMuJoCo._init_actuators, "_parallel_ball_limits", False):
        return
    root = ET.parse(MJCF_PATH).getroot()
    degrees = root.find("compiler").get("angle", "degree") == "degree"
    limits = {}
    for joint in root.findall(".//joint[@type='ball']"):
        if joint.get("limited") == "true":
            low, high = map(float, joint.get("range").split())
            if degrees:
                low, high = math.radians(low), math.radians(high)
            if low != 0 or not 0 < high <= math.pi:
                raise ValueError("Ball limits require range [0, positive angle <= pi]")
            limits[joint.get("name")] = high
    if not limits:
        return
    original = SolverMuJoCo._init_actuators

    def init_with_ball_limits(self, model, spec, *args, **kwargs):
        result = original(self, model, spec, *args, **kwargs)
        restored = set()
        for joint in spec.joints:
            name = next((n for n in limits if joint.name.endswith(n)), None)
            if name in limits:
                joint.limited = True
                high = limits[name]
                joint.range = [0.0, math.degrees(high) if spec.compiler.degree else high]
                restored.add(name)
        if restored != set(limits):
            raise RuntimeError(f"Ball limit template mapping mismatch: {restored} vs {set(limits)}")
        lower = model.joint_limit_lower.numpy()
        upper = model.joint_limit_upper.numpy()
        starts = model.joint_qd_start.numpy()
        for index, label in enumerate(model.joint_label):
            name = next((n for n in limits if label.endswith(n)), None)
            if name in limits:
                start = int(starts[index])
                lower[start:start + 3] = 0.0
                upper[start:start + 3] = limits[name]
        model.joint_limit_lower.assign(lower)
        model.joint_limit_upper.assign(upper)
        print(f"[Ball limits] Restored total rotation limits: { {n: math.degrees(v) for n, v in limits.items()} }", flush=True)
        return result

    init_with_ball_limits._parallel_ball_limits = True
    SolverMuJoCo._init_actuators = init_with_ball_limits
