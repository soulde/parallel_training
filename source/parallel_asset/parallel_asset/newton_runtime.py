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
