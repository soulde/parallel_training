# Isaac Lab Task and Robot Asset Package Refactor

## Goal

Refactor `parallel_training` into two installable distributions so robot assets and their contracts can be consumed independently from Isaac Lab tasks. Preserve the existing repository workflow, task IDs, task behavior, model files, and local motion data.

## Current state

- The repository currently builds one `parallel_training` distribution from `src/parallel_training`.
- That package contains both robot assets and AMP/velocity task code, and owns the `isaaclab.tasks` entry point.
- The closed-chain MJCF asset module imports joint constants from AMP task MDP code. This makes the asset layer depend on the training layer.
- The serial URDF and closed-chain MJCF represent intentionally different robot interfaces. The MJCF contains the closed-chain rods, passive ankle joints, and closure equalities; it must remain the simulation model for closed-chain tasks.
- The repository has untracked motion files under `data/`. They are user data and are out of scope for this refactor.

## Package boundaries

Create two sibling source distributions:

1. `source/parallel_asset/`
   - Python import package: `parallel_asset`.
   - Distribution: `parallel-asset`.
   - Owns robot descriptions, mesh resources, robot configuration, joint/action contracts, asset profile, deploy contracts, and robot-specific simulator/retarget adapters.
   - Must not import `parallel_training`, Isaac Lab task modules, or task MDP modules.

2. `source/parallel_training/`
   - Python import package and distribution: `parallel_training`.
   - Owns AMP and velocity task implementations, MDP terms, environment/runner configurations, and the `isaaclab.tasks` entry point.
   - Depends on `parallel-asset` and resolves model/config resources through the asset package API.

Both packages follow the Isaac Lab extension layout with `setup.py`, `pyproject.toml`, `config/extension.toml`, and an importable Python package. The asset package keeps resources inside its Python package and includes nested resources in built distributions; it uses no symlinks for package data. The asset package installs `jsonschema` for runtime contract validation.

The repository root becomes the development workspace and retains shared formatting, lint, test, and environment configuration where practical. The documented editable installation must install both distributions into the selected Isaac Lab environment. Existing scripts and task launch commands should continue to work from the repository root.

## Asset ownership and model contract

- Move the existing URDF, closed-chain MJCF, and their referenced mesh files into package resources without changing geometry or joint semantics.
- Keep the URDF and MJCF as distinct descriptions. Document the intended consumers and the mapping between their controllable joints rather than claiming they are topology-equivalent.
- Put the canonical names and ordering for the 12 motor-controlled joints, AMP reference joints, passive ankle joints, rod joints, and relevant bodies/sites in the asset contract. Task MDP code consumes this contract; the asset package never imports task code.
- Expose resource paths using package-resource-safe APIs so editable installs and built wheels do not depend on the repository's current working directory.
- Keep exactly one canonical profile at `parallel_asset/description/profile.json`, validated by the skill's version 2 schema. It records canonical joint order, groups and named joint orders; movable joint parent/child topology, source joint limits, defaults, actuator limits and armature; root/body order and roles; body sites; tracking anchor; and nominal root height. The schema is minimally extended with `ball` to represent the actual closed-chain rod joints. Model selection, the distinct URDF/MJCF roles, and provenance/license are recorded in adjacent package documentation because the canonical profile schema has no fields for them.
- Store the copied, versioned profile schema at `parallel_asset/description/schemas/profile.schema.json` and the deployment schema at `parallel_asset/deploy/schemas/deploy.schema.json`.
- Store task deployment documents at `parallel_asset/deploy/<task>/deploy.json`. They record `step_dt`, effective actuator gains in canonical joint order, action and observation interfaces, and profile-aware references. The training configuration explicitly selects its deployment document.
- Keep robot-specific retargeting profiles, source scaling/offset data, format adapters, and simulator adapters in the asset distribution. Generic retargeting algorithms and source-dataset parsers remain in their existing tool package. Register asset adapters through package entry points when the consuming tool discovers targets that way.
- Keep compatibility import shims under `parallel_training.assets` only where existing scripts or user-facing APIs require them. Shims must delegate to `parallel_asset` and must not restore a dependency from asset code to training code.
- Keep the existing `isaaclab.tasks` task IDs and their registration behavior. The entry point is declared only by the training distribution.
- Provide package-owned train/play entry points in the training distribution; repository shell/Python wrappers delegate to them and preserve current CLI defaults.

## Canonical profile and deployment contracts

- Add the skill's canonical version 2 robot profile at `description/profile.json`. It records the canonical controlled-joint order/groups, joint and body topology, source joint limits, defaults, actuator hard limits and armature, body roles/orders/sites, tracking anchor, and nominal root height. Extend the schema joint type enum with `ball` for MJCF rod joints. The closed-chain MJCF is the profile's topology source; the serial URDF's distinct role and joint mapping are documented alongside the source assets because the canonical profile schema has no model-reference fields.
- Validate profile structure and semantic references: every declared joint/body/site must exist in the selected model; controlled joints must be unique and ordered; passive joints must not appear as policy action joints; and the selected closed-chain model must retain its equality constraints.
- Add a versioned deployment schema and a deployment configuration for the direct-motor AMP task. Extend the skill schema to record task identifier, model/profile reference, canonical joint order, and AMP reference metadata. The configuration records action ordering and scaling, observation group names and dimensions, control and simulation rates, and effective actuator parameters needed to reproduce policy inference.
- Treat the deployment configuration as an explicit contract. Do not infer joint order from XML enumeration or duplicate actuator settings in unrelated files without validation.
- Record asset source/provenance and license information in a package-owned provenance document alongside the descriptions. The canonical profile schema does not define provenance fields. Record only facts supported by repository history or source records; mark unverified provenance as unresolved rather than guessing.

## Compatibility and migration

- Preserve Gym task IDs, action/observation dimensions, AMP reference dimensions, task rewards, termination behavior, RSI behavior, and existing motion dataset paths.
- Preserve the direct-motor task's 12-motor action order and established actuator settings. Preserve legacy task configurations that remain registered.
- Update internal imports to use `parallel_asset` contracts. Keep thin compatibility shims for established `parallel_training.assets` imports when needed; remove a shim only with evidence that it is unused and no documented public API depends on it.
- Move robot-specific sim2sim or retargeting adapters into the asset distribution only if they are robot-description adapters. Generic tooling may remain a separate package but must consume the asset API instead of reaching into training internals.
- Do not stage, copy, rename, or rewrite the untracked `data/` motion files.

## Validation

Validation should be lightweight and must not start a full training run:

- Build and install both distributions editable in the configured Isaac Lab 3.0 EA environment.
- Verify package metadata contains exactly one task entry point, owned by `parallel_training`, and that all existing Gym task IDs still register.
- Validate profile and deployment files against their schemas and semantic model references.
- Load package resources from outside the repository working directory; resolve all URDF/MJCF mesh paths.
- Parse the closed-chain MJCF and verify expected motor, passive, rod, and equality-constraint contracts.
- Instantiate representative task configurations and check action/observation dimensions, ordering, and effective actuator values.
- Run a small zero-action or random-action environment smoke check when the matching runtime and resources are available.
- Run relevant unit tests and a Kit-less import/registration smoke where supported. Use Isaac Lab runtime smoke only if its installed environment is healthy and GPU resources are available; do not launch a training run for package validation.
- Confirm `git status` still shows the user's `data/` as untracked and untouched.

## Out of scope

- Changing robot geometry, offsets, joint axes, limits, actuator tuning, or motion-retargeting results.
- Changing task rewards, command ranges, observations, action semantics, or training hyperparameters.
- Replacing the closed-chain model with the serial URDF or claiming the two descriptions are interchangeable.
- Moving or modifying user datasets, checkpoints, logs, or training outputs.
- Starting or resuming a full reinforcement-learning training job.

## Acceptance criteria

1. `parallel-asset` and `parallel_training` install independently, with training depending on asset and asset importing no training code.
2. Robot descriptions and mesh resources load correctly from package resources in editable and built installations.
3. A validated profile v2 and direct-motor AMP deployment contract describe the actual closed-chain robot and task interfaces.
4. Existing task IDs and task contracts remain compatible.
5. The checks in the validation section pass, and no user data is staged or modified.
