#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
TEST_ENVS="${PARALLEL_NEWTON_ENVS:-1}"
TEST_ITERS="${PARALLEL_NEWTON_ITERS:-1}"
source /home/jvwei/env_isaaclab/bin/activate
# Use the same pinned algorithm checkout as Docker, not the old host checkout.
RSL_RL_ROOT="${PARALLEL_RSL_RL_SOURCE:-/home/jvwei/.cache/parallel_training/rsl_rl/71bcfc17521a89acf71eaa6ef3be7264ce981a60}"
export PYTHONPATH="$ROOT/src/parallel_training:$ROOT/src/parallel_asset:$RSL_RL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="${PARALLEL_AMP_MOTION_DIR:-$ROOT/data/closed_chain_csv50_20261003}"
# None means RSI uses the same dataset, with its independently configured joints.
unset PARALLEL_AMP_RSI_MOTION_DIR
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Newton-Flat --num_envs "$TEST_ENVS" \
    --max_iterations "$TEST_ITERS" --device cuda:0 \
    --run_name "newton-${TEST_ENVS}x${TEST_ITERS}-$(date -u +%Y%m%dT%H%M%SZ)-$$" "$@"
