# Task-Selected PD Gains Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make each task-selected deploy the source of position-servo gain settings and derive matching Kp/Kd in Isaac Lab and `robot_deploy_real`.

**Architecture:** The shared asset package exposes pure gain-resolution helpers that accept a deploy and the single profile referenced by that deploy. Task configuration selects its own `deployment_config` and applies resolved gains to articulation and action config. The C++ runtime resolves the selected deploy against its runtime-selected profile, retaining explicit Kp/Kd contracts for compatibility.

**Tech Stack:** Python, Isaac Lab config classes, JSON deploy/profile documents, C++17, nlohmann/json.

**Spec:** `docs/superpowers/specs/2026-10-30-task-selected-pd-gains-design.md`

## Global Constraints

- The asset package must not read or select a canonical deploy at import time.
- Use profile actuator `armature` as output-side equivalent inertia; do not apply gear ratio again.
- Preserve the explicit Kp/Kd contract method.
- Do not change current motor tuning values, effort limits, action scale, or randomization ranges.
- Do not change virtual-joint PD tasks that do not consume a deploy.

## Review Focus

- Every controlled joint is mapped exactly once to a motor tuning entry.
- Non-finite or non-positive frequency, damping ratio, and inertia are rejected.
- Explicit-gain deploys remain loadable when no frequency method is specified.
- Optional cached vectors cannot silently diverge from derived gains.
- Multiple tasks can select distinct deploys without mutating shared asset defaults.

---

### Task 1: Pure asset gain resolver and deploy contract

**Files:**
- Modify: `src/parallel_asset/parallel_asset/actuator_gains.py`
- Modify: `src/parallel_asset/parallel_asset/deploy.py`
- Modify: `src/parallel_asset/parallel_asset/deploy/schemas/deploy.schema.json`
- Modify: `src/parallel_asset/parallel_asset/deploy/amp_motor_flat/deploy.json`
- Modify: `src/parallel_asset/parallel_asset/parallel.py`

**Interfaces:**
- Produces `resolve_joint_gains(deploy, profile) -> (stiffness_by_joint, damping_by_joint)` and no-argument-free asset configuration factory behavior.
- Selected deploy actuator contract contains `gain_method`, a complete `motor_by_joint` map, and `motor_tuning`; explicit method consumes `stiffness` and `damping` vectors.

- [ ] Remove module-level default deploy reads and joint-to-motor constants from `actuator_gains.py`; make calculation accept the deploy and profile explicitly.
- [ ] Validate schema and joint/motor mappings for explicit and natural-frequency methods; validate cached vectors only when present.
- [ ] Add `natural_frequency_damping_ratio` configuration to the existing motor deploy, preserving its current motor frequency and damping-ratio settings.
- [ ] Keep `parallel.py` as generic zero-gain robot configuration; remove deploy-derived gains from module import.

### Task 2: Task-owned gain application in Isaac Lab

**Files:**
- Modify: `src/parallel_training/parallel_training/tasks/amp/config/parallel/env_cfg.py`
- Modify: `src/parallel_training/parallel_training/tasks/amp/mdp/parallel_interface.py`

**Interfaces:**
- Consumes Task 1 `load_deploy()` and `resolve_joint_gains()`.
- `AmpMotorFlatEnvCfg.deployment_config` remains the selector; scene actuator and motor-position action get the same resolved per-joint gains from that selection.

- [ ] Resolve the selected deploy from each motor task config, rather than a global robot constant.
- [ ] Apply grouped actuator gains to the articulation and ordered per-joint gain vectors to `RandomizedMotorPositionActionCfg`.
- [ ] Preserve action randomization behavior while allowing individual motor-group gains.
- [ ] Ensure rough motor tasks inherit the same selection path and can override their deploy independently.

### Task 3: C++ runtime resolution

**Files:**
- Modify: `/home/jvwei/robot_deploy_real/src/robot_deploy/include/robot_deploy/deploy.hpp`
- Modify: `/home/jvwei/robot_deploy_real/src/robot_deploy/src/deploy.cpp`
- Modify: `/home/jvwei/robot_deploy_real/src/robot_deploy/src/inference_runtime.cpp`
- Modify: `/home/jvwei/robot_deploy_real/src/robot_deploy/schemas/deploy.schema.json`

**Interfaces:**
- Consumes runtime-selected deploy path and loaded `RobotProfile`.
- `validate_deploy_for_profile` resolves the final vectors into `DeployContract.stiffness/damping` before inference uses them.

- [ ] Parse optional explicit gain arrays and natural-frequency motor map/tuning without requiring both methods at load time.
- [ ] For the frequency method, derive gains from the selected profile's actuator armature and deploy joint map using the same formula and validation as Python.
- [ ] Keep optional cached arrays out of the runtime gain source; preserve legacy explicit contracts.
- [ ] Confirm runtime continues consuming only the resolved contract vectors.

### Task 4: Contract and operator documentation

**Files:**
- Modify: `src/parallel_asset/parallel_asset/MOTOR_SYSTEM_IDENTIFICATION_REPORT.md`
- Modify: relevant deploy/runtime configuration documentation in both repositories.

- [ ] Document task-level deploy selection and the `gain_method` contract, including formula and inertia meaning.
- [ ] Document that runtime training/inference does not run deploy conformance checks and cached vectors are not the frequency method's source of truth.
- [ ] Review both repository diffs for accidental changes to unrelated experiment files; leave all pre-existing untracked data untouched.

**Verification:** Runtime does not run deploy conformance checks. Use the dedicated deploy contract checker when standards validation is requested; this feature task does not run that checker or automated tests.
