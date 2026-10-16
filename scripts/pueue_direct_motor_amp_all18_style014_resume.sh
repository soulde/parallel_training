#!/usr/bin/env bash
set -euo pipefail
cd /home/jvwei/parallel_training
export PARALLEL_DEBUG_NAN=1
export PARALLEL_DEBUG_PHYSICS=1
export PARALLEL_TRAIN_MAX_ITERATIONS=8500
export PARALLEL_TRAIN_CHECKPOINT="/home/jvwei/parallel_training/logs/rsl_rl/parallel_amp_motor_flat/2026-10-15_23-23-42_direct-motor-amp-shared-data-noA236-supportfix-substeps5-pd40-ankle20-kd1-ar5e-4-mu0to3-formal-4096x8500-20261015T152339Z-72492/model_1500.pt"
exec ./scripts/pueue_direct_motor_amp_all18_style014.sh formal
