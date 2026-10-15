#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MODE="${1:-}"
case "$MODE" in
    smoke)
        NUM_ENVS=1
        MAX_ITERATIONS=1
        ;;
    formal)
        NUM_ENVS=4096
        MAX_ITERATIONS=10000
        ;;
    *)
        echo "Usage: $0 {smoke|formal}" >&2
        exit 2
        ;;
esac

cd "$ROOT"
source /home/jvwei/env_isaaclab_ea/bin/activate
export PYTHONPATH="/home/jvwei/.cache/parallel_training/rsl_rl/5d9e2d1388152ac4736e793943b0eb9641356821"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PARALLEL_AMP_MOTION_DIR="$ROOT/data/closed_chain_tuned_amp_20261008"
export PARALLEL_AMP_MOTION_FILE_PATTERN='amp_(?!walk_sideway).*\.npz'

# The current RSL-RL runner has a file pattern for AMP expert data but not RSI.
# Give its RSI dataset a filtered, read-only view made from symlinks.
RSI_FILTER_DIR="$(mktemp -d /tmp/parallel-training-rsi-no-lateral.XXXXXX)"
for motion_file in "$ROOT"/data/closed_chain_tuned_rsi_all_20261008/rsi_*.npz; do
    motion_name="$(basename "$motion_file")"
    case "$motion_name" in
        *sideway*) continue ;;
    esac
    ln -s "$motion_file" "$RSI_FILTER_DIR/$motion_name"
done
if ! compgen -G "$RSI_FILTER_DIR/*.npz" >/dev/null; then
    echo "No non-lateral RSI motions found in $ROOT/data/closed_chain_tuned_rsi_all_20261008" >&2
    exit 1
fi
export PARALLEL_AMP_RSI_MOTION_DIR="$RSI_FILTER_DIR"

RUN_NAME="direct-motor-amp-no-lateral-10k-${MODE}-${NUM_ENVS}x${MAX_ITERATIONS}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
exec python scripts/train_parallel_newton.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat \
    --num_envs "$NUM_ENVS" \
    --max_iterations "$MAX_ITERATIONS" \
    --device cuda:0 \
    --run_name "$RUN_NAME"
