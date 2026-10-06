# Direct Motor AMP Task Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a separately registered flat AMP task that directly controls all 12 motors while keeping the AMP discriminator and RSI reference on the original 12 robot joint coordinates.

**Architecture:** Add one canonical 12-motor order (`DIRECT_JOINT_NAMES + MOTOR_JOINT_NAMES`), Isaac Lab's standard joint position action, and motor-space policy/critic observations. Give the new task a copied robot asset config with DCMotor PD gains while keeping the baseline asset unchanged. Reuse the existing AMP feature and RSI pipeline, rename its generalized joint-state interface to AMP terminology with compatibility aliases, and register a new flat task and runner while retaining the baseline registration.

**Tech Stack:** Python, Isaac Lab ManagerBasedRLEnv and `JointPositionActionCfg`, Newton/MJWarp, Gymnasium, RSL-RL AMP.

**Spec:** [2026-10-06-direct-motor-amp-design.md](../specs/2026-10-06-direct-motor-amp-design.md)

## Global Constraints

- Policy and critic proprioceptive joint observations use the 12 actuated motor joints: eight direct hip/knee joints and four ankle rocker motor joints.
- The policy action has 12 values ordered by those same motor joints, scaled by `0.5` from default positions, and not clipped.
- AMP discriminator observations and motion references retain the existing 12 generalized joint coordinates; do not change AMP reference dimensions or reorder AMP joint features.
- Keep the existing task ID and runner behavior available for comparison.
- Do not launch a training run as part of implementation verification.
- Preserve the pre-existing uncommitted task edits and `data/` files in the worktree; do not stage or overwrite them as part of unrelated implementation commits.

## Review Focus

- Motor order mismatches between action values, observations, gains, limits, and joint IDs: inspect every consumer against the single canonical tuple.
- Standard actuator configuration mismatch: inspect the eight direct hip/knee limits and four rocker limits, and verify PD gains are set only in the motor task's robot config.
- AMP coordinates accidentally replaced with motor coordinates: inspect discriminator config, AMP observations, and RSI dimensions separately from actor/critic observations.
- New task accidentally reuses the old action or runner configuration: inspect Gym entry points and each config object's action and observation group types.
- Closed-chain reset state loses passive ankle/rod values: inspect the existing fixed RSI state path and ensure the new config continues using it unchanged.

---

### Task 1: Establish AMP joint naming and canonical motor interface

**Files:**
- Modify: `src/parallel_training/assets/parallel.py`
- Modify: `src/parallel_training/tasks/amp/mdp/parallel_interface.py`
- Modify: `src/parallel_training/tasks/amp/mdp/__init__.pyi`
- Modify: `src/parallel_training/tasks/amp/config/parallel/agents/rsl_rl_ppo_cfg.py`
- Modify: `src/parallel_training/tasks/amp/config/parallel/env_cfg.py`

**Interfaces:**
- Produces: `AMP_JOINT_NAMES: tuple[str, ...]`, `MOTOR_CONTROL_JOINT_NAMES: tuple[str, ...]`, `parallel_amp_joint_pos(env, asset_cfg) -> torch.Tensor`, and `parallel_amp_joint_vel(env, asset_cfg) -> torch.Tensor`.
- `MOTOR_CONTROL_JOINT_NAMES` is exactly `DIRECT_JOINT_NAMES + MOTOR_JOINT_NAMES`.
- Keep the existing `VIRTUAL_JOINT_NAMES`, `parallel_virtual_joint_pos`, and `parallel_virtual_joint_vel` as aliases while the retained baseline task uses them.

- [ ] Define the AMP joint names as the existing left/right hip, knee, ankle pitch, and ankle roll order; alias the old constant to the new tuple.
- [ ] Add AMP-named position and velocity accessors with the existing tensor behavior; make old accessor names delegate to them.
- [ ] Define the canonical motor-control tuple once and update the RSL-RL `joint_names`, existing AMP observations, and reward/termination references to use AMP names without changing their order or dimensions.
- [ ] Update the MDP type stub exports for the new names while keeping the compatibility exports.
- [ ] Review the resulting config references to confirm the AMP joint feature order and dimensions are unchanged.

### Task 2: Configure standard motor position action and motor observations

**Files:**
- Modify: `src/parallel_training/tasks/amp/mdp/parallel_interface.py`
- Modify: `src/parallel_training/tasks/amp/mdp/__init__.pyi`
- Modify: `src/parallel_training/tasks/amp/config/parallel/env_cfg.py`

**Interfaces:**
- Consumes: `MOTOR_CONTROL_JOINT_NAMES` from Task 1.
- Produces: `parallel_motor_joint_pos(env, asset_cfg) -> torch.Tensor` and `parallel_motor_joint_vel(env, asset_cfg) -> torch.Tensor`.
- The new task uses Isaac Lab's `JointPositionActionCfg` with `joint_names=list(MOTOR_CONTROL_JOINT_NAMES)`, `preserve_order=True`, `scale=0.5`, `use_default_offset=True`, and default `clip=None`.

- [ ] Add motor position and velocity accessors that gather in canonical motor order, independent of articulation enumeration order.
- [ ] Add a motor-control robot asset config derived from `PARALLEL_NEWTON_ROBOT_CFG`, with stiffness `80.0` and damping `2.5` for each DCMotor group; keep the baseline asset's zero gains unchanged.
- [ ] Export the motor accessors through `mdp/__init__.pyi`.
- [ ] Add a distinct motor-observation group/config component for the new task; actor and critic joint position/velocity terms both use the motor accessors, while AMP terms remain on Task 1 AMP accessors.
- [ ] Review action buffers, default targets, observations, gains, effort limits, and joint IDs against the same 12-name tuple.

### Task 3: Register the new flat task and runner

**Files:**
- Modify: `src/parallel_training/tasks/amp/config/parallel/env_cfg.py`
- Modify: `src/parallel_training/tasks/amp/config/parallel/agents/rsl_rl_ppo_cfg.py`
- Modify: `src/parallel_training/tasks/amp/config/parallel/__init__.py`

**Interfaces:**
- Consumes: the standard motor action config and motor observation config from Task 2.
- Produces: `AmpMotorFlatEnvCfg`, `AmpMotorFlatPPORunnerCfg`, and Gym ID `ParallelTraining-Amp-Parallel-Motor-Flat`.

- [ ] Define `AmpMotorFlatEnvCfg` as a flat task config that selects direct motor actions and motor policy/critic observations while reusing the current scene, commands, events, rewards, terminations, Newton settings, AMP observations, and RSI state path.
- [ ] Keep reward joint-count scaling tied to the 12 AMP joints and leave the existing AMP reward/style interface unchanged.
- [ ] Define `AmpMotorFlatPPORunnerCfg` with the current AMP algorithm and observation groups; set a distinct experiment name and keep discriminator joint names on `AMP_JOINT_NAMES`.
- [ ] Disable runner action clipping for the new task (`clip_actions = None`) so motor offsets remain unclipped.
- [ ] Register `ParallelTraining-Amp-Parallel-Motor-Flat` with the new environment and runner entry points; leave existing Gym IDs and entry points intact.
- [ ] Review registration strings and config class paths against the module layout; use `git diff --check` as the final whitespace check.

## Verification limits

No tests will be added or run unless requested. Do not start training. Review configuration dimensions, joint-name ordering, effort limits, registration paths, AMP feature compatibility, and RSI reuse by code inspection; run only `git diff --check` for whitespace errors.
