#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODE="${1:-}"
case "$MODE" in
    smoke)
        NUM_ENVS=1
        MAX_ITERATIONS=1
        ;;
    formal)
        NUM_ENVS=4096
        MAX_ITERATIONS=30000
        ;;
    *)
        echo "Usage: $0 {smoke|formal}" >&2
        exit 2
        ;;
esac

cd "$ROOT"
source /home/jvwei/env_isaaclab_ea/bin/activate
export PYTHONPATH="/home/jvwei/.cache/parallel_training/rsl_rl/71bcfc17521a89acf71eaa6ef3be7264ce981a60"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/closed_chain_tuned_amp_20261008"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_(?!walk_sideway)(?!.*__A236(?:_|\.)).*\.npz'

# RSI samples full named joint states from the same filtered AMP dataset.
unset PARALLEL_AMP_RSI_MOTION_DIR

# Start a fresh policy, regardless of inherited resume environment variables.
unset PARALLEL_TRAIN_CHECKPOINT
export PARALLEL_AMP_STYLE_REWARD_SCALE=0.14
export PARALLEL_AMP_COORDINATE_FRAME=heading
export PARALLEL_DEBUG_NAN=1
export PARALLEL_DEBUG_PHYSICS=1
RUN_NAME="direct-motor-amp-fresh-heading-data-ranges-noA236-armature09to11-dt005-style014-supportfix-substeps1-pd40-ankle20-kd1-ar5e-4-mu0to3-${MODE}-${NUM_ENVS}x${MAX_ITERATIONS}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs "$NUM_ENVS" \
    --max_iterations "$MAX_ITERATIONS" \
    --device cuda:0 \
    --run_name "$RUN_NAME" \
    --seed 42
