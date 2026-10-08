#!/usr/bin/env bash
set -euo pipefail

export PARALLEL_DEBUG_NAN=1
exec /home/jvwei/parallel_training/scripts/pueue_direct_motor_amp_training.sh diagnostic
