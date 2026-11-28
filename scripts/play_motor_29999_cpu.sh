#!/usr/bin/env bash
set -euo pipefail
cd /home/jvwei/parallel_training
source /home/jvwei/env_isaaclab/bin/activate
export PYTHONPATH=/home/jvwei/.cache/parallel_training/rsl_rl/91f0ff82846bfda90b066cbdd128a309c73ff5d7
export PARALLEL_AMP_MOTION_DIR=/home/jvwei/parallel_training/data/closed_chain_tuned_amp_20261008
export PARALLEL_DEBUG_NAN=0
export PARALLEL_DEBUG_PHYSICS=0
exec python scripts/play_motor_29999.py \
    --task ParallelTraining-Amp-Parallel-Motor-Flat --device cpu \
    --num_envs 1 --max-visible-envs 1 --real-time \
    --checkpoint /home/jvwei/parallel_training/logs/rsl_rl/parallel_amp_motor_flat/2026-10-09_13-41-45_direct-motor-amp-variable-dof-aligned-formal-4096x30000-20261009T054142Z-2908727/model_29999.pt \
    env.sim.physics.solver_cfg.use_mujoco_cpu=true \
    env.actions.motor_position.stiffness=80.0 \
    env.actions.motor_position.ankle_stiffness=80.0 \
    env.actions.motor_position.damping=2.5 \
    env.actions.motor_position.stiffness_multiplier_range='[1.0,1.0]' \
    env.actions.motor_position.damping_multiplier_range='[1.0,1.0]' \
    env.actions.motor_position.motor_zero_offset_range='[0.0,0.0]' \
    env.scene.robot.actuators.hips.stiffness=80.0 \
    env.scene.robot.actuators.hips.damping=2.5 \
    env.scene.robot.actuators.knees.stiffness=80.0 \
    env.scene.robot.actuators.knees.damping=2.5 \
    env.scene.robot.actuators.ankle_motors.stiffness=80.0 \
    env.scene.robot.actuators.ankle_motors.damping=2.5 \
    env.observations.policy.enable_corruption=false
