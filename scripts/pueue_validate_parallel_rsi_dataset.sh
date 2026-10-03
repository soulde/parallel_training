#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'Usage: %s <motion-npz-directory>\n' "$0" >&2
  exit 2
fi

cd /home/jvwei/parallel_training
source /home/jvwei/env_isaaclab_ea/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec python scripts/validate_parallel_rsi_dataset.py "$1"
