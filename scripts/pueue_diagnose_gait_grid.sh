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


export PARALLEL_GAIT_DIAGNOSTIC_OUTPUT=/home/jvwei/parallel_training/delivery/gait_grid_23500_original.npz
export PARALLEL_GAIT_MIRROR_MODE=original
export PARALLEL_GAIT_PHASE_STEPS=600
export PARALLEL_GAIT_COMMANDS='[[-0.3,0,0],[-0.5,0,0],[0.3,0,0],[-0.3,0.25,0],[-0.3,-0.25,0],[-0.3,0,0.4],[-0.3,0,-0.4],[0,0.3,0],[0,-0.3,0],[0,0,0.5],[0,0,-0.5],[0,0,0],[0.7,0,0]]'
python scripts/diagnose_backward_gait.py --task ParallelTraining-Amp-Parallel-Motor-Flat --checkpoint /home/jvwei/parallel_training/logs/rsl_rl/parallel_amp_motor_flat/2026-11-07_09-51-28_amp-flat-newcollisions-selfcollision-100k-20261107T014812Z-153720/model_23500.pt --num_envs 32 --max_visible_envs 512 --visualizer none --device cuda:0 --seed 42  env.events.reset_from_reference.params.terrain_clearance=0.0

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


export PARALLEL_GAIT_DIAGNOSTIC_OUTPUT=/home/jvwei/parallel_training/delivery/gait_grid_23500_average.npz
export PARALLEL_GAIT_MIRROR_MODE=average
export PARALLEL_GAIT_PHASE_STEPS=600
export PARALLEL_GAIT_COMMANDS='[[-0.3,0,0],[-0.5,0,0],[0.3,0,0],[-0.3,0.25,0],[-0.3,-0.25,0],[-0.3,0,0.4],[-0.3,0,-0.4],[0,0.3,0],[0,-0.3,0],[0,0,0.5],[0,0,-0.5],[0,0,0],[0.7,0,0]]'
python scripts/diagnose_backward_gait.py --task ParallelTraining-Amp-Parallel-Motor-Flat --checkpoint /home/jvwei/parallel_training/logs/rsl_rl/parallel_amp_motor_flat/2026-11-07_09-51-28_amp-flat-newcollisions-selfcollision-100k-20261107T014812Z-153720/model_23500.pt --num_envs 32 --max_visible_envs 512 --visualizer none --device cuda:0 --seed 42  env.events.reset_from_reference.params.terrain_clearance=0.0
