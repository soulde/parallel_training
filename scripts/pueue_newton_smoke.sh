#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
TEST_ENVS="${PARALLEL_NEWTON_ENVS:-64}"
TEST_ITERS="${PARALLEL_NEWTON_ITERS:-1}"
source /home/jvwei/env_isaaclab_ea/bin/activate
# Use the same pinned algorithm checkout as Docker, not the old host checkout.
export PYTHONPATH=/home/jvwei/.cache/parallel_training/rsl_rl/964dfcae803485cbd7f10d67e7752843ebc7ebaf
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR=/home/jvwei/datasets/soma_uniform/retargeted/locomotion_parallel_except_fast_walk_20260928/parallel_npz50
export PARALLEL_AMP_RSI_MOTION_DIR=/home/jvwei/datasets/soma_uniform/rsi_zero_pose_20261002
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Newton-Flat --num_envs "$TEST_ENVS" \
    --max_iterations "$TEST_ITERS" --device cuda:0 \
    --run_name "newton-${TEST_ENVS}x${TEST_ITERS}-$(date -u +%Y%m%dT%H%M%SZ)-$$" "$@"
