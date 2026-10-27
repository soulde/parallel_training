#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export HEADLESS=1

probe_exit_status=0
for probe_side in left right; do
  if python "$ROOT/scripts/check_parallel_physx_topology.py" \
    --task ParallelTraining-Velocity-Parallel \
    --device cuda:0 \
    --seed 42 \
    --side "$probe_side" \
    --visualizer none; then
    :
  else
    probe_exit_status=1
  fi
done
exit "$probe_exit_status"
