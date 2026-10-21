#!/usr/bin/env bash
# Real, CPU-only image regression: schemas must exist before the first USD stage.
set -euo pipefail
IMAGE="${PARALLEL_DOCKER_IMAGE:-parallel-training:isaac-lab-3.0.0}"
docker run --rm --env OMNI_KIT_ACCEPT_EULA=YES --entrypoint /bin/bash \
    "$IMAGE" -lc '
source /isaac-sim/setup_python_env.sh
exec /opt/isaaclab-venv/bin/python - <<PY
from pxr import Usd, UsdPhysics
stage = Usd.Stage.CreateInMemory()
joint = UsdPhysics.RevoluteJoint.Define(stage, "/joint")
from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
assert joint.GetPrim().ApplyAPI("PhysxJointAPI")
assert joint.GetPrim().ApplyAPI("PhysicsJointStateAPI", "angular")
print("Docker standalone USD schema regression passed.")
PY
'
