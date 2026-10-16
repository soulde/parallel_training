#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CHECKPOINT="$ROOT/logs/rsl_rl/parallel_amp_motor_flat/2026-10-07_00-57-00_direct-motor-amp-4096x300-20261006T165657Z-2396642/model_299.pt"
if [[ ! -s "$CHECKPOINT" ]]; then
    echo "Resume checkpoint not found or empty: $CHECKPOINT" >&2
    exit 2
fi

cd "$ROOT"
source /home/jvwei/env_isaaclab_ea/bin/activate
export PYTHONPATH="/home/jvwei/.cache/parallel_training/rsl_rl/f449bca1b046698b40460b67213d2f30b91caf07"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/closed_chain_csv50_20261003"
export PARALLEL_AMP_RSI_MOTION_DIR="$ROOT/data/closed_chain_rsi_single_20261006"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*\.npz'
export PARALLEL_DEBUG_NAN=1

RUN_NAME="direct-motor-amp-resume-m299-to-30000-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Resume checkpoint: $CHECKPOINT"
echo "Resume iterations: 29700 (300 completed updates + 29700 additional updates = 30000 total)"
echo "Motion data: $PARALLEL_AMP_MOTION_DIR"
echo "RSI data: $PARALLEL_AMP_RSI_MOTION_DIR"
echo "Run name: $RUN_NAME"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs 4096 \
    --max_iterations 29700 \
    --device cuda:0 \
    --run_name "$RUN_NAME" \
    --checkpoint "$CHECKPOINT"
