#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
RSL_RL_ROOT="/home/jvwei/.cache/parallel_training/rsl_rl/80cb4eee4edde948445700c80da0a03816c81470"
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:$RSL_RL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

TASK="${PARALLEL_SMOKE_TASK:-ParallelTraining-Amp-Parallel-Motor-Flat}"
parallel-train \
  --task "$TASK" --num-envs 1 --max-iterations 1 \
  --run_name package-smoke-minimal --max-visible-envs 512 --viser-start-paused "$@"
parallel-train \
  --task "$TASK" --num-envs 512 --max-iterations 100 \
  --run_name package-smoke-representative --max-visible-envs 512 --viser-start-paused "$@"
