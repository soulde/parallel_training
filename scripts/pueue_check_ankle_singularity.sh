#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES

exec python "$ROOT/scripts/smoke_parallel_velocity.py" \
  --task ParallelTraining-Velocity-Parallel \
  --num_envs 1 \
  --steps 10 \
  --check_ankle \
  --device cuda:0 \
  --visualizer none
