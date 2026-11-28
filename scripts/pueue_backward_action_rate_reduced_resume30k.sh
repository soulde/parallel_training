#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
RSL_RL_ROOT="/home/jvwei/.cache/parallel_training/rsl_rl/80cb4eee4edde948445700c80da0a03816c81470"
MOTION_DIR="$ROOT/data/ball45_mujoco_limited_ramped_20261019"

[[ -d "$MOTION_DIR" ]] || { echo "Motion directory not found: $MOTION_DIR" >&2; exit 2; }
[[ -d "$RSL_RL_ROOT/rsl_rl" ]] || { echo "Pinned RSL-RL checkout not found: $RSL_RL_ROOT" >&2; exit 2; }

cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:$RSL_RL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$MOTION_DIR"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*[.]npz'
export PARALLEL_AMP_STYLE_REWARD_SCALE=0.06
export PARALLEL_AMP_COORDINATE_FRAME=body
export PARALLEL_DEBUG_NAN=1
unset PARALLEL_AMP_RSI_MOTION_DIR


RESUME_CKPT="/home/jvwei/parallel_training/logs/rsl_rl/parallel_amp_motor_flat/2026-11-08_13-17-26_backward-ar-reduced-fresh-5000-20261108T051709Z-333078/model_4999.pt"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "[smoke] resume checkpoint=$RESUME_CKPT action_rate=-0.0001 envs=32 iterations=2"
python scripts/train_parallel_newton.py --task ParallelTraining-Amp-Parallel-Motor-Flat --checkpoint "$RESUME_CKPT" --num_envs 32 --max_iterations 2 --visualizer none --device cuda:0 --seed 42 env.rewards.action_rate.weight=-0.0001 --run_name "backward-ar-reduced-resume-smoke-$STAMP"
echo "[formal] resume4999-to29999 action_rate=-0.0001 envs=4096 additional_iterations=25001"
exec python scripts/train_parallel_newton.py --task ParallelTraining-Amp-Parallel-Motor-Flat --checkpoint "$RESUME_CKPT" --num_envs 4096 --max_iterations 25001 --visualizer none --device cuda:0 --seed 42 env.rewards.action_rate.weight=-0.0001 --run_name "backward-ar-reduced-resume-5000-to30000-$STAMP"
