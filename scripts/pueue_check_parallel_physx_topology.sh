#!/usr/bin/env bash
set -euo pipefail

cd /home/jvwei/parallel_training
source /home/jvwei/env_isaaclab_ea/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
export HEADLESS=1

exec python /home/jvwei/parallel_training/scripts/check_parallel_physx_topology.py \
  --task ParallelTraining-Velocity-Parallel \
  --device cuda:0 \
  --seed 42
