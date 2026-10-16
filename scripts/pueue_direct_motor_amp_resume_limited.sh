#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CHECKPOINT="$ROOT/logs/rsl_rl/parallel_amp_motor_flat/2026-10-07_01-10-56_direct-motor-amp-resume-m299-to-30000-20261006T171053Z-2399417/model_12500.pt"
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

RUN_NAME="direct-motor-amp-limits-resume-m12500-to-30000-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Resume checkpoint: $CHECKPOINT"
echo "Resume iterations: 17498 (12502 updates completed; target total 30000)"
echo "Action clipping: DR02 runner clip_actions=100.0"
echo "Joint-limit reward: 16 controlled/AMP joints, weight=-1.0"
echo "Motion data: $PARALLEL_AMP_MOTION_DIR"
echo "RSI data: $PARALLEL_AMP_RSI_MOTION_DIR"
echo "Run name: $RUN_NAME"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs 4096 \
    --max_iterations 17498 \
    --device cuda:0 \
    --run_name "$RUN_NAME" \
    --checkpoint "$CHECKPOINT"
