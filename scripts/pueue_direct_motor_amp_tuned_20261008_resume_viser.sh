#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CHECKPOINT="$ROOT/logs/rsl_rl/parallel_amp_motor_flat/2026-10-08_22-51-24_direct-motor-amp-tuned-20261008-formal-4096x30000-20261008T145121Z-2751402/model_500.pt"
if [[ ! -s "$CHECKPOINT" ]]; then
    echo "Resume checkpoint not found or empty: $CHECKPOINT" >&2
    exit 2
fi

cd "$ROOT"
source /home/jvwei/env_isaaclab_ea/bin/activate
export PYTHONPATH="/home/jvwei/.cache/parallel_training/rsl_rl/5d9e2d1388152ac4736e793943b0eb9641356821"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/closed_chain_tuned_amp_20261008"
export PARALLEL_AMP_RSI_MOTION_DIR="$ROOT/data/closed_chain_tuned_rsi_all_20261008"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*\.npz'

RUN_NAME="direct-motor-amp-tuned-20261008-resume-m500-viser4096x512-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Resume checkpoint: $CHECKPOINT"
echo "Total training target: 30000 iterations (500 completed + 29500 additional)"
echo "Environment count: 4096; visible environments: 512"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs 4096 \
    --max_iterations 29500 \
    --device cuda:0 \
    --run_name "$RUN_NAME" \
    --checkpoint "$CHECKPOINT" \
    --visualizer viser \
    --max_visible_envs 512
