#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
RSL_RL_ROOT="/home/jvwei/.cache/parallel_training/rsl_rl/80cb4eee4edde948445700c80da0a03816c81470"
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:$RSL_RL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES

exec python "$ROOT/scripts/train_parallel_velocity.py" \
  --num_envs 1 \
  --max_iterations 1 \
  --seed 42 \
  --output_dir /home/jvwei/parallel_training/outputs/parallel_velocity_smoke_20260926_213750 \
  --device cuda:0 \
  --visualizer none
