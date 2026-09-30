# PhysX Parallel-Ankle Topology Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an Isaac Lab EA spawner post-process that moves the four spherical rod joints out of the main articulation and authors their foot-side spherical constraints against valid rigid bodies at the unchanged MJCF site anchors.

**Architecture:** Add a stage-local USD topology helper and connect it through a custom MJCF spawn function used by `PARALLEL_ROBOT_CFG`. Keep source MJCF and the MuJoCo model unchanged. Prove the rigid-body targets and anchors with synthetic USD tests, then run one small PhysX closure probe before the full Python test suite.

**Tech Stack:** Python 3.12, Isaac Lab 3.0 EA, USD Python schemas (`pxr.Usd`, `pxr.UsdGeom`, `pxr.UsdPhysics`), PhysX, MuJoCo, pytest, Pueue.

**Spec:** `docs/superpowers/specs/2026-09-26-physx-parallel-ankle-topology-design.md`

## Global Constraints

- Keep all rod-end joints spherical; do not convert any ball joint to revolute/hinge.
- Keep the MJCF as the shared source for MuJoCo and preserve its equality-connect semantics.
- Apply PhysX-specific changes only to the spawned USD stage; never rewrite source MJCF or generated USD cache files.
- Keep `PARALLEL_ROBOT_CFG` as the task-facing configuration and preserve existing motor/observation joint names.
- Run one deterministic environment for PhysX validation; do not launch full training as part of this work.
- Acceptance targets: reset rod closure error below `0.1 mm`; after `0.02 rad` isolated ankle-pitch target over `20 ms`, every rod closure error below `1 mm`, with no ankle motor at a limit.

## Review Focus

- Missing or duplicate expected joint/site names: preflight must fail before making any stage edits; test this in Task 1.
- Left/right mirrored anchor frames: check world anchor preservation for all eight site endpoints in Task 1 and both-side PhysX closure in Task 3.
- Repeated spawns/clones: applying the editor twice must not compound offsets or duplicate joints; test idempotence in Task 1.
- Robot prim spawned under a translated/rotated parent: local anchors must preserve the site-to-body relation; test with transformed synthetic bodies in Task 1.
- Existing GPU/Pueue use: inspect resource/queue state before simulator validation and do not interrupt or parallelize with a training workload; this is a preflight in Task 3.

---

### Task 1: Author and unit-test the USD topology editor

**Files:**
- Create: `src/parallel_training/assets/parallel_usd.py`
- Create: `tests/test_parallel_usd_topology.py`

**Interfaces:**
- Produces: `apply_parallel_ankle_physx_topology(robot_prim: Usd.Prim) -> None`.
- The helper receives the spawned robot prim. It discovers the four rod spherical joints, four `chain_*` spherical joints, and each constraint's two endpoint sites by their stable MJCF names.
- The helper preflights every required prim and owning `UsdPhysics.RigidBodyAPI` before mutation. It excludes only the four rocker-to-rod joints from the main articulation, resolves chain endpoint sites to rigid-body prims, and writes local anchor positions that preserve each site's world position.

- [ ] **Step 1: Write failing tests** for body-target resolution, anchor preservation under translated and rotated body/site transforms, rod-joint articulation exclusion, idempotence, and fail-before-mutation when a required endpoint is missing.
- [ ] **Step 2: Run the focused tests and verify RED.** Run: `source /home/jvwei/env_isaaclab_ea/bin/activate && python -m pytest -q tests/test_parallel_usd_topology.py`. Expected: failures because `apply_parallel_ankle_physx_topology` does not exist.
- [ ] **Step 3: Implement the helper.** Use a USD transform cache to compute each site's world-space anchor and transform it into the owning rigid body's local frame. Validate all names and schemas before writing any attribute. Preserve spherical joint types and existing local rotations; explicitly disable collision on directly jointed pairs only if it is not already disabled.
- [ ] **Step 4: Run focused tests and verify GREEN.** Run: `source /home/jvwei/env_isaaclab_ea/bin/activate && python -m pytest -q tests/test_parallel_usd_topology.py`. Expected: all tests pass; a second application produces the same USD relationships and anchor values.
- [ ] **Step 5: Run lint for changed Python files.** Run: `source /home/jvwei/env_isaaclab_ea/bin/activate && ruff check src/parallel_training/assets/parallel_usd.py tests/test_parallel_usd_topology.py`. Expected: exit 0.
- [ ] **Step 6: Commit Task 1.** `git add src/parallel_training/assets/parallel_usd.py tests/test_parallel_usd_topology.py && git commit -m "feat: add PhysX parallel ankle USD topology editor"`.

### Task 2: Wire the topology editor into MJCF spawning

**Files:**
- Modify: `src/parallel_training/assets/parallel_usd.py`
- Modify: `src/parallel_training/assets/parallel.py`
- Modify: `tests/test_parallel_usd_topology.py`

**Interfaces:**
- Consumes: `apply_parallel_ankle_physx_topology(robot_prim)` from Task 1.
- Produces: `spawn_parallel_mjcf(prim_path, cfg, translation=None, orientation=None)`, which delegates to Isaac Lab's MJCF spawner and applies the topology helper to each returned spawned prim before articulation initialization.

- [ ] **Step 1: Add a failing config test** that checks the robot config uses the custom MJCF spawner while preserving the MJCF asset path and current converter options.
- [ ] **Step 2: Run the config test and verify RED.** Run: `source /home/jvwei/env_isaaclab_ea/bin/activate && python -m pytest -q tests/test_parallel_usd_topology.py`. Expected: failure because `PARALLEL_ROBOT_CFG` still uses the stock spawner.
- [ ] **Step 3: Implement the custom spawner** by delegating conversion and spawning to Isaac Lab, then applying the editor to a single prim or each prim returned for a cloned path. Set only `PARALLEL_ROBOT_CFG.spawn.func` to this project spawner; leave other task configuration unchanged.
- [ ] **Step 4: Run focused tests and verify GREEN.** Run: `source /home/jvwei/env_isaaclab_ea/bin/activate && python -m pytest -q tests/test_parallel_usd_topology.py`. Expected: the custom function is selected and all converter settings match the previous config.
- [ ] **Step 5: Run lint and commit Task 2.** Run `ruff check src/parallel_training/assets/parallel_usd.py src/parallel_training/assets/parallel.py tests/test_parallel_usd_topology.py`, then commit only those files with `feat: postprocess MJCF USD for PhysX ankle loops`.

### Task 3: Add and run the deterministic PhysX closure probe

**Files:**
- Create: `scripts/check_parallel_physx_topology.py`
- Create: `scripts/pueue_check_parallel_physx_topology.sh`
- Modify: `tests/test_parallel_usd_topology.py` only if a test is needed for stable probe metric helpers.

**Interfaces:**
- Consumes: the custom-spawned `PARALLEL_ROBOT_CFG` from Task 2.
- Produces: a one-environment diagnostic that prints reset and post-excitation joint positions plus all four rod length errors for isolated left and right ankle-pitch targets.

- [ ] **Step 1: Write failing tests** for any extracted pure closure-error calculation used by the probe; include a known zero-error pose and a deliberately perturbed pose.
- [ ] **Step 2: Run those tests and verify RED.** Run the focused pytest file; expected: failure because the metric helper is not implemented.
- [ ] **Step 3: Implement the short probe.** Use zero gravity, no ground contact, deterministic seed, one environment, 20 ms per isolated `0.02 rad` target, and no training loop. Report all four rod errors, motor-limit proximity, finite state, and startup warnings/errors. Implement the Pueue shell wrapper with explicit `cd` and `source /home/jvwei/env_isaaclab_ea/bin/activate`.
- [ ] **Step 4: Run pure tests and lint.** Expected: all closure metric tests pass and both new Python files pass Ruff.
- [ ] **Step 5: Check `nvidia-smi`, `free -h`, and `pueue status`; submit only the short diagnostic to Pueue if resource policy allows.** Expected: no interruption of existing jobs and a completed log showing no closed-articulation or missing-body errors, reset errors `<0.1 mm`, perturbed errors `<1 mm`, and no ankle motor at a limit. If this exact acceptance is not met, record metrics and stop before training or unapproved solver tuning.
- [ ] **Step 6: Commit Task 3** with `test: add PhysX parallel ankle closure probe`.

### Task 4: Verify MuJoCo invariants and repository tests

**Files:**
- Modify: `tests/test_parallel_usd_topology.py` only if a missing invariant test is found.

- [ ] **Step 1: Run MJCF ankle geometry validation.** Run: `PYTHONPATH=src /home/jvwei/env_isaaclab_ea/bin/python scripts/validate_ankle_geometry.py`. Expected: existing left/right geometry and Jacobian validation passes unchanged.
- [ ] **Step 2: Verify MuJoCo model topology.** Load the canonical MJCF and assert `nq`, `nv`, `njnt`, and `neq` retain their pre-change counts; expected counts are `32`, `28`, `20`, and `4` respectively.
- [ ] **Step 3: Run focused and full test suites.** Run: `source /home/jvwei/env_isaaclab_ea/bin/activate && python -m pytest -q tests/test_parallel_usd_topology.py tests/test_parallel_ankle_mapping.py tests/test_mjcf_physx_ball_axes.py`, then `source /home/jvwei/env_isaaclab_ea/bin/activate && python -m pytest -q`. Expected: zero failures; report any pre-existing unrelated failures by test name.
- [ ] **Step 4: Review the final diff and status.** Confirm no MJCF/URDF collision, mesh, checkpoint, output, or unrelated user changes were edited by this plan.
