#!/usr/bin/env bash
set -euo pipefail

cd /home/jvwei/parallel_training
source /home/jvwei/env_isaaclab_ea/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES

exec python /home/jvwei/parallel_training/scripts/train_parallel_velocity_ea.py \
  --num_envs 1 \
  --max_iterations 1 \
  --seed 42 \
  --output_dir /home/jvwei/parallel_training/outputs/parallel_velocity_smoke_20260926_213750 \
  --device cuda:0 \
  --visualizer none
