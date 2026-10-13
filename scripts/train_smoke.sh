#!/usr/bin/env bash
set -euo pipefail

TASK="${PARALLEL_SMOKE_TASK:-ParallelTraining-Amp-Parallel-Motor-Flat}"
parallel-train \
  --task "$TASK" --num-envs 1 --max-iterations 1 \
  --run_name package-smoke-minimal --max-visible-envs 512 --viser-start-paused "$@"
parallel-train \
  --task "$TASK" --num-envs 512 --max-iterations 100 \
  --run_name package-smoke-representative --max-visible-envs 512 --viser-start-paused "$@"
