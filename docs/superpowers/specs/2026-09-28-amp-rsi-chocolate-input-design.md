# AMP RSI and Chocolate-Style Discriminator Input

**Status:** Implemented; static verification complete; runtime simulator validation not run
**Date:** 2026-09-28

## Goal

Bring the parallel robot's AMP reset initialization, discriminator observation contract, replay capacity, and training horizon in line with Chocolate `LegacyAmpPose`, while adapting joint and end-effector features to the parallel robot's 12-DOF virtual-joint interface.

## Confirmed Requirements

- Enable reference-state initialization (RSI) for both flat and rough tasks.
- Train for 100,000 iterations and set AMP replay capacity to 1,000,000 transitions.
- Align the online discriminator input and expert-motion features to Chocolate's ordering and semantics; do not pass privileged rough-terrain scans to AMP.
- Keep the existing project NPZ motion-data contract and use the configured `PARALLEL_AMP_MOTION_DIR`; do not modify the Chocolate repository or convert data as part of this change.
- Retain the existing 12 virtual joints; Chocolate's 23-DOF policy contract cannot be copied literally onto this robot.

## Design

### AMP observation contract

Use a Chocolate-style state vector adapted to the parallel robot:

1. 12 virtual-joint positions.
2. Relative positions of the configured four end-effectors in the pelvis frame (12 values).
3. Pelvis-frame linear and angular velocity (3 values each).
4. 12 virtual-joint velocities.

Do not include absolute root height or root orientation in the discriminator state. The rough critic's 187 terrain-height samples remain critic-only. The expert-motion dataset adapter must produce precisely the same feature order, frame convention, and dimensions as the live environment observation.

### RSI

Use the same algorithm-owned motion loader and feature/joint contract as AMP training. Expert AMP sampling and RSI must share one dataset reference-frame sampling/decoding function; RSI must not add a second motion-index selection or state-assembly path. The AMP agent exposes `sample_rsi(env_ids)`, which calls that shared function for one valid reference frame per requested environment and returns aligned joint position/velocity and root pose/twist tensors. The runner registers this agent method as the environment's RSI sampler after constructing the agent. The manager-based reset event consumes the registered sampler during every reset, including resets initiated internally by vectorized `env.step()`; it applies the sampled state to the requested environments.

The reset event is responsible for adapting the sampled motion root state to each environment origin and terrain surface, preserving terrain-tile identity and avoiding placement below terrain. Reset XY is anchored at the terrain generator's designated environment origin/spawn patch rather than carrying over the clip's horizontal trajectory offset; clip XY is irrelevant to these translation-invariant AMP features and may land on a different-height rough cell. The source root height is retained relative to that spawn origin with a small clearance. The event also clears action-history and contact-derived reset caches through the existing reset-manager order. The agent's motion loader remains algorithm-owned; the task/environment does not create a second loader or parse motion files. On startup, the runner must register the sampler before performing the initial RSI reset and refresh observations afterward, so the first rollout uses sampled states. If the configured motion directory is empty, missing, or has no compatible clips, fail early with a clear error instead of silently reverting to random reset.

### Training settings

- `max_iterations = 100_000` for flat and rough.
- `amp_replay_buffer_size = 1_000_000` for flat and rough.
- Keep current task/style reward scales (`0.8` / `0.04`), which represent Chocolate's task lerp `0.8` and AMP coefficient `0.2` under the local bounded-style reward implementation.

### Scope and compatibility

The online AMP observation and RSI reset event are in this project, while expert feature construction and motion sampling are implemented by the editable local `~/rsl_rl` package. The implementation will add an explicit Chocolate-style feature profile and a shared dataset reference-frame sampling/decoding API there. Expert transition sampling and `AMP.sample_rsi(env_ids)` both use that API; the AMP agent exposes RSI as the reset interface, and the runner registers it with the environment for the reset event to consume. The dataset remains private to the algorithm and task code receives sampled tensors only. Existing default motion-dataset behavior for unrelated tasks must remain unchanged. No checkpoints, datasets, or training outputs will be overwritten.

## Acceptance

- Flat and rough config both enable RSI, use 100,000 iterations, and allocate a 1,000,000-transition replay buffer.
- The live AMP group and expert-motion adapter have identical field order and dimensions; root height/orientation and rough-only terrain scan are absent from AMP input.
- A sampled frame initializes the expected 12 virtual joints and the robot root state without changing environment/tile identity.
- Invalid or incompatible motion data yields a clear initialization error.
- No full training run is part of this change. Follow the user's local instruction not to add or run tests unless requested; use lint, syntax/config checks, and a small non-training interface inspection only.

## Reset data flow

`OnPolicyRunner` constructs the AMP agent, registers `agent.sample_rsi` on the unwrapped environment, performs the initial reset, and refreshes the initial observation. For subsequent resets, Isaac Lab's reset event calls the registered sampler with its `env_ids`; the sampler returns exactly one aligned reference state per ID. The event applies those states and retains responsibility for environment-origin/terrain placement. This supports automatic resets inside `env.step()` without requiring the runner to predict done environments or maintaining a second motion loader in the task.
