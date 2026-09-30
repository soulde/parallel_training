#!/usr/bin/env bash
set -euo pipefail

cd /home/jvwei/parallel_training
source /home/jvwei/env_isaaclab_ea/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES

exec python /home/jvwei/parallel_training/scripts/smoke_parallel_velocity.py \
  --task ParallelTraining-Velocity-Parallel \
  --num_envs 1 \
  --steps 10 \
  --check_ankle \
  --device cuda:0 \
  --visualizer none
