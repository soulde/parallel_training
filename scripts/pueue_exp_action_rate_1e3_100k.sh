#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
RSL_RL_ROOT="/home/jvwei/.cache/parallel_training/rsl_rl/80cb4eee4edde948445700c80da0a03816c81470"
MOTION_DIR="$ROOT/data/ball45_mujoco_limited_ramped_20261019"
MODE="${1:-}"

case "$MODE" in
    smoke)
        NUM_ENVS=16
        MAX_ITERATIONS=2
        ;;
    formal)
        NUM_ENVS=4096
        MAX_ITERATIONS=100000
        ;;
    *)
        echo "Usage: $0 {smoke|formal}" >&2
        exit 2
        ;;
esac

[[ -d "$MOTION_DIR" ]] || { echo "Motion directory not found: $MOTION_DIR" >&2; exit 2; }
[[ -d "$RSL_RL_ROOT/rsl_rl" ]] || { echo "RSL-RL checkout not found: $RSL_RL_ROOT" >&2; exit 2; }

cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:$RSL_RL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$MOTION_DIR"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*[.]npz'
unset PARALLEL_AMP_RSI_MOTION_DIR
export PARALLEL_AMP_STYLE_REWARD_SCALE=0.06
export PARALLEL_AMP_COORDINATE_FRAME=body
export PARALLEL_DEBUG_NAN=1
export PARALLEL_DEBUG_PHYSICS=1

RUN_NAME="exp-action-rate-1e-3-ball45-all19-rough1to2cm-${MODE}-${NUM_ENVS}x${MAX_ITERATIONS}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Rough \
    --num_envs "$NUM_ENVS" \
    --max_iterations "$MAX_ITERATIONS" \
    --device cuda:0 \
    --run_name "$RUN_NAME" \
    --seed 42
