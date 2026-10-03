#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MOTION_DIR="/home/jvwei/datasets/soma_uniform/retargeted/locomotion_parallel_except_fast_walk_20260928/parallel_npz50"
RSI_MOTION_DIR="/home/jvwei/datasets/soma_uniform/rsi_zero_pose_20261002"
OUTPUT_DIR="$ROOT/logs/amp-rsi-zero-pose-smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$"

export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES

"$ROOT/scripts/docker_train.sh" build
exec "$ROOT/scripts/docker_train.sh" smoke \
    --motion-dir "$MOTION_DIR" \
    --rsi-motion-dir "$RSI_MOTION_DIR" \
    --output-dir "$OUTPUT_DIR"
