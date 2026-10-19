#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODE="${1:-}"
case "$MODE" in
    smoke)
        NUM_ENVS=16
        MAX_ITERATIONS=2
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
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/ball45_mujoco_limited_ramped_20261019"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*[.]npz'

# RSI samples full named joint states from the same all 19-clip AMP dataset.
unset PARALLEL_AMP_RSI_MOTION_DIR

# Full body-frame tracking, matching chocolate coordinate conventions.
export PARALLEL_AMP_STYLE_REWARD_SCALE=0.05
export PARALLEL_AMP_COORDINATE_FRAME=body
export PARALLEL_DEBUG_NAN=1
export PARALLEL_DEBUG_PHYSICS=1
RUN_NAME="amp-fresh-ball45-newdata-dt5ms-rough50-h01to02-asym-all19-toe42-body-linkvel-style005-pd80kd2p5-acc2e5-torque2e5-ar001-rms10-vxM06P1-vy05-yaw1-${MODE}-${NUM_ENVS}x${MAX_ITERATIONS}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Rough \
    --num_envs "$NUM_ENVS" \
    --max_iterations "$MAX_ITERATIONS" \
    --device cuda:0 \
    --run_name "$RUN_NAME" \
    --seed 42
