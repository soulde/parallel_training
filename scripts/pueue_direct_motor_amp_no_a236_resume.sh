#!/usr/bin/env bash
set -euo pipefail
cd /home/jvwei/parallel_training
export PARALLEL_DEBUG_NAN=1
export PARALLEL_DEBUG_PHYSICS=1
export PARALLEL_TRAIN_MAX_ITERATIONS=8500
export PARALLEL_TRAIN_CHECKPOINT="/home/jvwei/parallel_training/logs/rsl_rl/parallel_amp_motor_flat/2026-10-15_22-51-53_direct-motor-amp-rsi-supportfix-substeps5-pd40-ankle20-kd1-ar5e-4-mu0to3-formal-4096x9000-20261015T145150Z-66390/model_1500.pt"
exec ./scripts/pueue_direct_motor_amp_no_lateral_10k.sh formal
