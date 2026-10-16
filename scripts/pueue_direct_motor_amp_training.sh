#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODE="${1:-}"
case "$MODE" in
    smoke)
        NUM_ENVS=1
        MAX_ITERATIONS=1
        ;;
    train)
        NUM_ENVS=4096
        MAX_ITERATIONS=100
        ;;
    formal)
        NUM_ENVS=4096
        MAX_ITERATIONS=30000
        ;;
    diagnostic)
        NUM_ENVS=4096
        MAX_ITERATIONS=300
        ;;
    *)
        echo "Usage: $0 {smoke|train|formal|diagnostic}" >&2
        exit 2
        ;;
esac

cd "$ROOT"
source /home/jvwei/env_isaaclab_ea/bin/activate
export PYTHONPATH="/home/jvwei/.cache/parallel_training/rsl_rl/f449bca1b046698b40460b67213d2f30b91caf07"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/closed_chain_csv50_20261003"
export PARALLEL_AMP_RSI_MOTION_DIR="$ROOT/data/closed_chain_rsi_single_20261006"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*\.npz'

RUN_NAME="direct-motor-amp-${NUM_ENVS}x${MAX_ITERATIONS}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs "$NUM_ENVS" \
    --max_iterations "$MAX_ITERATIONS" \
    --device cuda:0 \
    --run_name "$RUN_NAME"
