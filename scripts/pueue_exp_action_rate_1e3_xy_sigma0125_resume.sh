#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
RSL_RL_ROOT="/home/jvwei/.cache/parallel_training/rsl_rl/80cb4eee4edde948445700c80da0a03816c81470"
MOTION_DIR="$ROOT/data/ball45_mujoco_limited_ramped_20261019"
RESUME_CKPT="$ROOT/logs/rsl_rl/parallel_amp_motor_rough/2026-10-24_18-11-42_exp-action-rate-1e-3-ball45-all19-rough1to2cm-formal-4096x100000-20261024T101139Z-1256899/model_52500.pt"

[[ -d "$MOTION_DIR" ]] || { echo "Motion directory not found: $MOTION_DIR" >&2; exit 2; }
[[ -d "$RSL_RL_ROOT/rsl_rl" ]] || { echo "RSL-RL checkout not found: $RSL_RL_ROOT" >&2; exit 2; }
[[ -f "$RESUME_CKPT" ]] || { echo "Checkpoint not found: $RESUME_CKPT" >&2; exit 2; }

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

RUN_NAME="exp-action-rate-1e3-xy-sigma0125-resume-52500-to-100000-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Rough \
    --num_envs 4096 \
    --max_iterations 47500 \
    --checkpoint "$RESUME_CKPT" \
    --device cuda:0 \
    --run_name "$RUN_NAME" \
    --seed 42
