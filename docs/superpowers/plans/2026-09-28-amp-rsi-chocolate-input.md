# AMP RSI and Chocolate-Style Input Implementation Plan

> **Implementation status:** Implemented; static verification complete. Automated tests and training were intentionally not run per user-level instructions. Runtime simulator behavior remains unverified.

**Goal:** Enable motion-based reset initialization, match online/expert AMP features to Chocolate semantics using the current 12 virtual joints, and align training horizon and replay capacity.

**Architecture:** Keep NPZ loading and all motion-frame sampling in the local editable `~/rsl_rl` AMP dataset/agent. A single dataset reference-frame sampler and decoder serves both expert AMP sampling and `AMP.sample_rsi(env_ids)`, preventing duplicated frame selection or state assembly. The runner registers the agent method on the environment; the reset event calls it for each reset batch, then applies the returned state with environment/terrain offsets.

**Tech Stack:** Python, PyTorch, Isaac Lab EA manager-based environments, local editable `~/rsl_rl` AMP implementation, NPZ motion data.

**Spec:** `docs/superpowers/specs/2026-09-28-amp-rsi-chocolate-input-design.md`

## Global Constraints

- Use the existing `PARALLEL_AMP_MOTION_DIR` NPZ bank; do not modify Chocolate source or convert datasets.
- Keep the 12 virtual-joint interface and keep rough terrain scans out of the AMP discriminator.
- Online and expert AMP vectors are 42 values in this order: joint positions, four pelvis-relative end-effector positions, pelvis-frame linear velocity, pelvis-frame angular velocity, joint velocities.
- Do not include absolute root height or root orientation in the discriminator state.
- Set flat and rough to 100,000 iterations and AMP replay capacity 1,000,000.
- Do not start training, overwrite checkpoints/data, or add/run tests unless explicitly requested.

## Review Focus

- Expert AMP sampling and RSI use the same dataset frame-selection and state-decoding path; add no second independent sampling/concatenation implementation.
- Each requested `env_id` receives exactly one sampled reference state, in matching order; empty IDs are a no-op and invalid motion data fails clearly.
- Runner registers the sampler before the first RSI reset and refreshes observations afterward; automatic resets inside `env.step()` can reach the registered sampler.
- Reset placement retains terrain-tile identity, offsets the sampled root to the environment origin, and accounts for terrain elevation.
- AMP online/expert dimensions and field order are 42 and identical; only rough critic receives the 187 terrain-height samples.

---

### Task 1: Share reference-frame sampling and state decoding in the AMP dataset/agent

**Files:**
- Modify: `/home/jvwei/rsl_rl/rsl_rl/datasets/base_motion_dataset.py`
- Modify: `/home/jvwei/rsl_rl/rsl_rl/datasets/soma_motion_dataset.py`
- Modify: `/home/jvwei/rsl_rl/rsl_rl/algorithms/amp.py`

**Interfaces:**
- Add opt-in dataset option `observation_profile: str = "default"`; preserve the current default feature behavior for all existing users.
- Add one shared dataset API `sample_reference_frames(batch_size: int) -> dict[str, torch.Tensor]`. It selects valid motion/frame indices and decodes aligned fields: AMP observation at the sampled frame, its valid next-frame AMP observation for expert transitions, joint position/velocity, root position/quaternion, and root linear/angular velocity. All fields use the same selected indices.
- Implement `sample_amp_observations(batch_size)` by consuming the shared sampler's AMP current/next observations and concatenating them into transitions; do not maintain a separate random-index path for training expert samples.
- Add `AMP.sample_rsi(env_ids: torch.Tensor) -> dict[str, torch.Tensor]`. It calls the same dataset `sample_reference_frames(len(env_ids))` used by expert sampling and returns only the aligned reset state fields, with batch order corresponding exactly to `env_ids`.
- For profile `"chocolate"`, each AMP frame observation is 42 values: joint positions `[12]`, selected pelvis-relative body positions `[12]`, pelvis-frame linear velocity `[3]`, pelvis-frame angular velocity `[3]`, joint velocities `[12]`.

- [x] Inspect NPZ contracts and current transition/frame indexing; retain valid next-frame pairing and all default-profile behavior.
- [x] Add the shared reference-frame selection/decoding API and route expert transition sampling through it.
- [x] Add chocolate observation-profile projection with the exact field order/frame convention; preserve the existing default profile.
- [x] Allow Soma loading to infer embedded complete body names where needed; reject unresolved requested end-effectors clearly.
- [x] Implement `AMP.sample_rsi(env_ids)` as a thin wrapper over the shared dataset sampler, without duplicating random selection, transforms, or state assembly.
- [x] Thread `observation_profile` through `AMP.construct_algorithm` and its dataset constructor.
- [x] Run Ruff and Python syntax compilation on changed files only; do not run tests or training.

### Task 2: Add the live AMP observation and RSI reset event

**Files:**
- Create: `src/parallel_training/tasks/amp/mdp/reference_state.py`
- Modify: `src/parallel_training/tasks/amp/mdp/__init__.pyi`
- Modify: `src/parallel_training/tasks/amp/config/parallel/env_cfg.py`

**Interfaces:**
- Add `chocolate_amp_observation(env, asset_cfg, key_body_names) -> torch.Tensor`, returning the exact 42-value profile from Task 1.
- Add `reset_from_amp_reference(env, env_ids, asset_cfg, xy_range) -> None`. It reads the sampler registered by the runner, calls it as `sampler(env_ids)`, and applies returned root/joint state to those IDs.
- Register the sampler through an explicit environment attribute/setter with a clear error if RSI is enabled but the runner did not register one. The reset event must not construct or load a motion dataset.
- End-effector order is `left_toe`, `right_toe`, `left_ankle_roll_link`, `right_ankle_roll_link`.

- [x] Implement online features from the 12 virtual joints and pelvis-frame body/root kinematics, excluding root height/orientation.
- [x] Implement reset application: anchor root XY to the terrain generator's designated environment origin/spawn patch, retain sampled root height relative to the origin, and write root pose/twist plus joint position/velocity for `env_ids`.
- [x] Reset action-history/contact-derived caches through the environment's existing reset-manager order after applying RSI state.
- [x] Replace random reset-root and reset-joint events with the single RSI event; preserve unrelated startup randomization and interval pushes.
- [x] Configure AMP observation terms and algorithm body names with the same four-body order.
- [x] Run Ruff and Python syntax compilation on changed files only; do not run tests or training.

### Task 3: Register the agent sampler in the runner and sequence the initial reset

**Files:**
- Modify: `/home/jvwei/rsl_rl/rsl_rl/runners/on_policy_runner.py`
- Modify: `/home/jvwei/rsl_rl/rsl_rl/env/vec_env.py` only if an existing environment registration/reset API requires a narrow adapter.

**Interfaces:**
- After `construct_algorithm`, when the agent exposes `sample_rsi` and RSI is enabled, register that bound method on the unwrapped environment using the setter/attribute defined in Task 2.
- Perform the initial environment reset only after registration, then refresh cached observations so the first rollout sees RSI state. Do not reset twice or alter non-AMP runner behavior.
- Subsequent automatic reset events call the registered `agent.sample_rsi(env_ids)`; the runner does not predict done IDs or sample reset states itself.

- [x] Inspect VecEnv reset return/caching semantics and choose the smallest compatible runner integration.
- [x] Register sampler after agent construction and before the first RSI reset; ensure the observation used by `learn()` is refreshed after reset.
- [x] Guard the integration so algorithms without RSI keep existing startup/reset behavior.
- [x] Run Ruff and Python syntax compilation on changed files only; do not run tests or training.

### Task 4: Align flat/rough configuration and statically verify wiring

**Files:**
- Modify: `src/parallel_training/tasks/amp/config/parallel/agents/rsl_rl_ppo_cfg.py`
- Modify: `src/parallel_training/tasks/amp/config/parallel/env_cfg.py` only if earlier tasks need config wiring changes.

**Interfaces:**
- Flat and rough both use `max_iterations = 100_000`, `amp_replay_buffer_size = 1_000_000`, and enable RSI.
- Keep task/style reward scales `0.8` / `0.04` unchanged.
- Rough terrain scan stays critic-only.

- [x] Set shared iteration/replay values and enable RSI for both tasks without changing experiment names or unrelated optimizer settings.
- [x] Statically inspect sampler registration, reset-event use of env IDs, shared dataset sample path, and initial observation refresh.
- [x] Statically inspect flat/rough inheritance, feature profile, dimensions/order, replay/iteration values, and reward scales.
- [x] Run Ruff, syntax compilation, and `git diff --check` for touched files only; do not run tests or training.
- [x] Review status/diff and confirm no motion assets, checkpoints, outputs, or unrelated user changes were modified.
