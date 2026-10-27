#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODE="${1:-}"
case "$MODE" in
    smoke)
        NUM_ENVS=1
        MAX_ITERATIONS=1
        VISUALIZER=none
        MAX_VISIBLE_ENVS=1
        ;;
    formal)
        NUM_ENVS=4096
        MAX_ITERATIONS=30000
        VISUALIZER=viser
        MAX_VISIBLE_ENVS=512
        ;;
    *)
        echo "Usage: $0 {smoke|formal}" >&2
        exit 2
        ;;
esac

cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:/home/jvwei/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/closed_chain_tuned_amp_20261008"
unset PARALLEL_AMP_RSI_MOTION_DIR
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*\.npz'

RUN_NAME="direct-motor-amp-variable-dof-aligned-${MODE}-${NUM_ENVS}x${MAX_ITERATIONS}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs "$NUM_ENVS" \
    --max_iterations "$MAX_ITERATIONS" \
    --visualizer "$VISUALIZER" \
    --max_visible_envs "$MAX_VISIBLE_ENVS" \
    --device cuda:0 \
    --run_name "$RUN_NAME"
