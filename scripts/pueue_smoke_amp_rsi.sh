#!/usr/bin/env bash
set -euo pipefail

cd /home/jvwei/parallel_training
source /home/jvwei/env_isaaclab_ea/bin/activate

export OMNI_KIT_ACCEPT_EULA=YES
export PARALLEL_AMP_MOTION_DIR=/home/jvwei/datasets/soma_uniform/filtered/retargeted/locomotion_parallel_except_fast_walk_20260928/parallel_npz50

python - <<'PY'
from pxr import Usd

version = Usd.GetVersion()
if version != (0, 25, 11):
    raise RuntimeError(f"Expected Isaac Sim 6.1 USD 25.11 before task imports, got {version}")

import parallel_training.tasks.amp.config.parallel.env_cfg  # noqa: F401, E402

print(f"[INFO] Task configuration loaded with Isaac Sim USD {version}.")
PY

exec isaaclab train \
  --rl_library rsl_rl \
  --task ParallelTraining-Amp-Parallel-Flat \
  --num_envs 1 \
  --max_iterations 1 \
  --run_name amp-rsi-smoke-20260929 \
  --device cuda:0
