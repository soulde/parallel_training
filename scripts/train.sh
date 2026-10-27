#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
RSL_RL_ROOT="/home/jvwei/.cache/parallel_training/rsl_rl/80cb4eee4edde948445700c80da0a03816c81470"
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:$RSL_RL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec parallel-train "$@"
