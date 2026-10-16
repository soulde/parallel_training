#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PARALLEL_DEBUG_NAN=1
export PARALLEL_TRAIN_MAX_ITERATIONS=9000
export PARALLEL_TRAIN_CHECKPOINT="$ROOT/logs/rsl_rl/parallel_amp_motor_flat/2026-10-15_18-10-22_direct-motor-amp-no-lateral-pd40-ankle20-kd1-ar5e-4-mu0to3-formal-4096x10000-20261015T101019Z-52212/model_1000.pt"
exec "$ROOT/scripts/pueue_direct_motor_amp_no_lateral_10k.sh" formal
