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

STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
TASK="ParallelTraining-Amp-Parallel-Motor-Flat"

echo "[smoke] task=$TASK envs=4096 iterations=100 terrain=plane motions=$MOTION_DIR"
PARALLEL_DEBUG_PHYSICS=1 python scripts/train_parallel_newton.py \
    --task "$TASK" \
    --num_envs 4096 \
    --max_iterations 100 \
    --visualizer none \
    --device cuda:0 \
    --seed 42 \
    env.scene.robot.spawn.force_usd_conversion=true \
    --run_name "amp-flat-newcollisions-selfcollision-smoke-$STAMP"

echo "[formal] task=$TASK envs=4096 iterations=100000 terrain=plane motions=$MOTION_DIR"
exec python scripts/train_parallel_newton.py \
    --task "$TASK" \
    --num_envs 4096 \
    --max_iterations 100000 \
    --visualizer viser \
    --max_visible_envs 512 \
    --viser-start-paused \
    --device cuda:0 \
    --seed 42 \
    env.scene.robot.spawn.force_usd_conversion=true \
    --run_name "amp-flat-newcollisions-selfcollision-100k-$STAMP"
