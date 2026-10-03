#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
TEST_ENVS="${PARALLEL_NEWTON_ENVS:-1}"
TEST_ITERS="${PARALLEL_NEWTON_ITERS:-1}"
source /home/jvwei/env_isaaclab_ea/bin/activate
# Use the same pinned algorithm checkout as Docker, not the old host checkout.
export PYTHONPATH="${PARALLEL_RSL_RL_SOURCE:-/home/jvwei/.cache/parallel_training/rsl_rl/5d9e2d1388152ac4736e793943b0eb9641356821}"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="${PARALLEL_AMP_MOTION_DIR:-$ROOT/data/closed_chain_csv50_20261003}"
# None means RSI uses the same dataset, with its independently configured joints.
unset PARALLEL_AMP_RSI_MOTION_DIR
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Newton-Flat --num_envs "$TEST_ENVS" \
    --max_iterations "$TEST_ITERS" --device cuda:0 \
    --run_name "newton-${TEST_ENVS}x${TEST_ITERS}-$(date -u +%Y%m%dT%H%M%SZ)-$$" "$@"
