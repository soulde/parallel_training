#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
RSL_RL_ROOT="/home/jvwei/.cache/parallel_training/rsl_rl/80cb4eee4edde948445700c80da0a03816c81470"
cd "$ROOT"
source /home/jvwei/env_isaaclab/bin/activate
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:$RSL_RL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/ball45_mujoco_limited_ramped_20261019"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_.*[.]npz'
export PARALLEL_AMP_STYLE_REWARD_SCALE=0.06
export PARALLEL_AMP_COORDINATE_FRAME=body
export PARALLEL_DEBUG_NAN=1
export PARALLEL_DEBUG_PHYSICS=1
unset PARALLEL_AMP_RSI_MOTION_DIR

exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs 4096 \
    --max_iterations 100 \
    --visualizer none \
    --device cuda:0 \
    --seed 42 \
    --run_name "amp-flat-oldmodel-oldpd-diagnostic-$(date -u +%Y%m%dT%H%M%SZ)-$$" \
    env.deployment_config=deploy/amp_motor_flat/diagnostic_legacy_gains.json \
    env.scene.robot.spawn.asset_path=/home/jvwei/parallel_training/src/parallel_asset/parallel_asset/description/mjcf/diagnostic_previous_96f5c8f.xml
