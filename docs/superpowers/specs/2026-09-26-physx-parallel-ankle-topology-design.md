# PhysX Parallel-Ankle Topology Design

**Status:** Draft for user review
**Date:** 2026-09-26

## Goal

Simulate the robot's existing spatial parallel-ankle mechanism in Isaac Lab EA / PhysX without changing its physical joint types or the MuJoCo model. The immediate symptom is loop-closure drift: a 0.02 rad left ankle-pitch target previously produced about 13 mm error on one right rod after 20 ms.

## Confirmed Constraints and Evidence

- The MJCF is the canonical ankle-geometry source. Each rod has a spherical joint at the rocker and an equality `connect` constraint at the foot.
- The generated USD contains four spherical `chain_*` constraints with `excludeFromArticulation = true`; setting it false made PhysX report a closed articulation as unsupported and auto-exclude the constraints. That experiment produced no valid error measurement.
- A prior PhysX test showed that setting the MJCF ball-joint `axis="1 0 0"` removes importer axis warnings but does not materially change loop drift. Keep that metadata; do not treat it as the fix.
- Keep all rod-end spherical joints. Do not convert them to revolute/hinge joints: neither URDF nor the available MJCF geometry specifies pin axes, and changing a spherical joint to a hinge removes rotational freedom and changes the mechanism.
- No full training run is part of this change. Use a deterministic one-environment physics probe first.

## Design

### Recommended topology

Retain the main leg as a kinematic-tree articulation and detach only the four rod bodies from that articulation. In the generated USD, mark each `*_ankle_rod_[ab]_joint` (the rocker-to-rod spherical joint) as excluded from the articulation. Keep these spherical joints active as maximal-coordinate PhysX constraints. Keep each existing foot-side `chain_*` spherical constraint active and external as well. Each rod is then a standalone rigid body constrained at both ends, while the rest of the robot remains in the existing articulation.

The MJCF converter currently authors the foot-side joint relationships using site prim paths. In the post-import stage pass, resolve each endpoint site to its owning rigid-body prim and author the joint's `body0` / `body1` relationships to those rigid bodies. Compute `localPos0` and `localPos1` from the site world-space anchor into each rigid body's local frame so the physical anchor remains exactly at the MJCF site. Preserve spherical joint type, endpoint orientation, rod mass/inertia, collision geometry, and the MJCF-derived joint frames. Disable collision between bodies directly connected by each new external joint if the importer has not already disabled it.

Implement this as an Isaac Lab MJCF spawn wrapper in the project asset layer: invoke the existing MJCF converter/spawner, then perform idempotent USD edits on the spawned prim before articulation initialization. Do not rewrite the source MJCF or generated USD cache in place. The `PARALLEL_ROBOT_CFG` remains the single configuration consumed by task code; the custom spawner is isolated behind its `MjcfFileCfg.func` entry point.

### Alternatives considered

1. **Recommended — detach rods and repair external-joint body/anchor relationships.** Smallest topology change; retains the documented spatial spherical joints and existing motor/observation interfaces.
2. **Split each complete ankle or leg into multiple articulations.** A valid fallback if the rod-only split is rejected by PhysX, but it changes more of the asset hierarchy and articulation interfaces, so defer unless the focused probe demonstrates it is needed.
3. **Replace spherical joints with revolute joints.** Rejected without CAD evidence of pin axes. It changes degrees of freedom and may overconstrain the spatial linkage.

Isaac Sim documents closed-loop handling by breaking the articulation tree at a spatial constraint, and recommends separate articulations with constraints for complex cases. OpenUSD's joint descriptor distinguishes the connected rigid-body paths from the joint endpoint frames, supporting the body-target/anchor-frame post-processing described above. References: [Isaac Sim closed-loop structures](https://docs.isaacsim.omniverse.nvidia.com/latest/robot_setup/rig_closed_loop_structures.html), [Isaac Sim closed-loop troubleshooting](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/robot_setup/troubleshooting.html), [OpenUSD UsdPhysicsJointDesc](https://openusd.org/release/api/struct_usd_physics_joint_desc.html).

## Components and Data Flow

1. `assets/parallel_usd.py` (new): wraps MJCF conversion/spawning and applies the PhysX-specific rod and loop-joint edits to the spawned stage.
2. `assets/parallel.py`: points `PARALLEL_ROBOT_CFG` at the wrapper while leaving initialization, actuator, and observation joint names unchanged.
3. `tests/`: pure USD/topology tests for the edit logic where possible, plus a simulator-backed probe for PhysX behavior.
4. `scripts/`: deterministic short probe that reports all four rod errors at reset and after isolated ankle-pitch excitation; it must not be used as a training entry point.

The source MJCF remains shared with MuJoCo and keeps its original spherical joint and equality-constraint semantics. Only the spawned USD stage receives PhysX topology changes.

## Failure Handling and Rollback

- Fail loudly if any expected rod joint, site, owning rigid body, or chain constraint is absent, ambiguous, or already points at an unexpected body. Never partially patch a stage and continue simulation.
- Make the edit idempotent so repeated spawn/clone operations do not duplicate constraints or compound transforms.
- Keep changes scoped to the spawned robot prim; do not mutate converter cache files or global stage state.
- If PhysX rejects the split or the acceptance probe regresses, restore the original `MjcfFileCfg` spawner selection. Keep the experiment diagnostic and do not start training.

## Acceptance and Verification

1. USD topology inspection finds exactly four detached rod joints and four external chain constraints, with valid rigid-body endpoints and anchor positions matching the MJCF sites within `1e-5 m` at the initialized pose.
2. Isaac Lab EA / PhysX starts a one-environment scene without closed-articulation errors or missing-body/joint warnings for these eight constraints.
3. At reset, each rod closure error is below `0.1 mm`. After a 0.02 rad left ankle-pitch target and 20 ms of simulation, every rod closure error is below `1 mm`, and no ankle motor reaches a limit. If this target is not achieved, stop and report the measured result before considering solver-iteration changes or a larger articulation split.
4. Run the same isolated test on both left and right ankle excitation; confirm finite joint states and no unintended passive-ankle actuation.
5. Load the unchanged MJCF in MuJoCo and verify joint/equality counts and the existing ankle-geometry validation remain unchanged.
6. Run the focused Python tests and the repository test suite. A successful smoke test is not evidence of long-horizon training stability; do not launch a full training job as part of acceptance.

## Non-goals

- Changing spherical rod-end joints to revolute joints.
- Editing collision geometry, rod dimensions, MJCF equality anchors, actuator mapping, or RL rewards.
- Claiming long-horizon or hardware fidelity based only on the short closure probe.
