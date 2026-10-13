# Isaac Lab Task and Robot Asset Package Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split robot assets and Isaac Lab tasks into independently installable `parallel-asset` and `parallel_training` distributions while preserving existing task and model behavior.

**Architecture:** A root uv workspace manages `source/parallel_asset` and `source/parallel_training`. The asset distribution owns package resources, robot contracts, the profile and deploy schemas, and model adapters; the training distribution depends on the asset API and alone owns Isaac Lab task registration. Existing `parallel_training.assets` imports remain as thin compatibility shims where callers still use them.

**Tech Stack:** Python 3.12, uv workspace, setuptools editable distributions, Isaac Lab 3.0 EA task entry points, JSON Schema, pytest, MuJoCo XML parsing, `importlib.resources`.

**Spec:** `docs/superpowers/specs/2026-10-13-isaaclab-task-assets-refactor-design.md`

## Global Constraints

- Keep the URDF and closed-chain MJCF as distinct descriptions with their current topology and semantics.
- Preserve existing Gym task IDs, task behavior, action/observation contracts, AMP dimensions, RSI behavior, and motion dataset paths.
- Keep the 12-motor action order explicit and stable; do not derive it from MJCF enumeration.
- The asset package must not import `parallel_training`, task modules, or MDP modules.
- Declare the `isaaclab.tasks` entry point only in the training distribution.
- Do not stage, copy, rename, rewrite, or delete untracked files in `data/`.
- Do not launch full training as part of this refactor.

## Review Focus

- A built wheel may omit nested STL/XML resources; Task 2 checks wheel resource presence and path resolution.
- A profile may refer to misspelled or wrong-model joints, bodies, or sites; Task 3 tests semantic rejection.
- Passive ankle and rod joints can accidentally enter policy actions; Tasks 3 and 5 assert role separation and exact motor order.
- Legacy imports and task registration can silently break during package moves; Task 5 runs import compatibility and registration checks.
- Deploy metadata can drift from the actual task's gain, scale, dimensions, or rates; Task 4 compares it with effective task configuration values.

---

## File Map

- `pyproject.toml`: root uv workspace, shared tooling and development dependency configuration.
- `source/parallel_asset/pyproject.toml`: setuptools build backend and independently buildable asset distribution metadata.
- `source/parallel_asset/setup.py` and `source/parallel_asset/config/extension.toml`: Isaac Lab asset extension metadata.
- `source/parallel_training/setup.py` and `source/parallel_training/config/extension.toml`: Isaac Lab training extension metadata.
- `source/parallel_asset/parallel_asset/`: asset API, joint contracts, robot configurations, description resources, schemas, profile, deploy files, and robot-specific adapters.
- `source/parallel_training/pyproject.toml`: setuptools build backend, training distribution metadata, dependency on `parallel-asset`, and sole Isaac Lab task entry point.
- `source/parallel_training/parallel_training/`: moved task package plus compatibility shims for legacy `parallel_training.assets` imports.
- `tests/`: package independence, resource loading, schema semantics, deploy consistency, task registration and behavior regression coverage.
- `scripts/`, `sim2sim/`, `README.md`: update repository consumers to use the new asset API and document installation and contracts.
- Existing Docker build/run/entrypoint files: install both distributions through the repository's container workflow.
- `docs/superpowers/specs/2026-10-13-isaaclab-task-assets-refactor-design.md`: approved design.

## Tasks

### Task 1: Establish the two-distribution uv workspace

**Files:**
- Modify: `pyproject.toml`
- Create: `source/parallel_asset/pyproject.toml`
- Create: `source/parallel_asset/setup.py`
- Create: `source/parallel_asset/config/extension.toml`
- Create: `source/parallel_asset/parallel_asset/__init__.py`
- Create: `source/parallel_training/pyproject.toml`
- Create: `source/parallel_training/setup.py`
- Create: `source/parallel_training/config/extension.toml`
- Create: `tests/test_package_metadata.py`

**Interfaces:**
- Produces workspace members `parallel-asset` and `parallel_training`.
- Training declares a local workspace dependency on `parallel-asset` and the existing `isaaclab.tasks` entry point.
- Asset metadata has no Isaac Lab task dependency or task entry point.

- [x] **Step 1: Add metadata tests** for both distributions' names, workspace membership, local dependency, and exclusive task entry point.
- [x] **Step 2: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_package_metadata.py`** and confirm the tests fail against the single-distribution layout.
- [x] **Step 3: Convert the root project to the development workspace** while retaining shared uv sources, constraints, lint and test settings; add both package pyprojects with the Isaac Lab compatible setuptools backend and correct package metadata.
- [x] **Step 4: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_package_metadata.py && uv lock --check`**; confirm only training metadata declares the task entry point.
- [x] **Step 5: Run `uv build source/parallel_asset && uv build source/parallel_training`** and inspect both wheel metadata for distribution names, dependencies, and entry points.

### Task 2: Move robot assets and establish the one-way asset API

**Files:**
- Move: `src/parallel_training/assets/data/urdf/` to `source/parallel_asset/parallel_asset/description/urdf/`
- Move: `src/parallel_training/assets/data/mjcf/` to `source/parallel_asset/parallel_asset/description/mjcf/`
- Move/adapt: `src/parallel_training/assets/{ankle_mapping.py,mjcf_closed_chain.py,mjcf_markers.py,newton_runtime.py,parallel.py}` into `source/parallel_asset/parallel_asset/`
- Modify: `src/parallel_training/tasks/amp/mdp/parallel_interface.py`
- Create: `source/parallel_asset/parallel_asset/joints.py`
- Create: `source/parallel_asset/parallel_asset/resources.py`
- Create: `tests/test_parallel_asset_package.py`
- Create: `tests/test_parallel_asset_resources.py`

**Interfaces:**
- `parallel_asset.joints` exports immutable ordered tuples for direct motor joints, ankle motor joints, all 12 motor-control joints, AMP reference joints, passive ankle joints, and rod joints.
- `parallel_asset.resources` exports `get_asset_path(relative_path: str) -> pathlib.Path` for installed package resources and validates referenced resource existence.
- Asset functions and robot configs no longer import task-layer constants.

- [x] **Step 1: Add failing package-boundary tests** that import `parallel_asset`, inspect asset-module imports, assert the canonical 12-joint order, and load URDF/MJCF plus mesh files outside the repository cwd.
- [x] **Step 2: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_parallel_asset_package.py tests/test_parallel_asset_resources.py`** and confirm missing package/API/resource failures.
- [x] **Step 3: Move robot asset code/resources** and define canonical joint constants in `parallel_asset.joints`; configure `setup.py` package data to include nested resources but exclude bytecode, then resolve package resources with `importlib.resources`.
- [x] **Step 4: Update task MDP imports** to consume `parallel_asset.joints`; ensure no asset module imports training or MDP code.
- [x] **Step 5: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_parallel_asset_package.py tests/test_parallel_asset_resources.py && uv build source/parallel_asset`**; confirm all XML/STL resources are present in the wheel.

### Task 3: Add the canonical profile v2 and semantic validator

**Files:**
- Create: `source/parallel_asset/parallel_asset/description/profile.json`
- Create: `source/parallel_asset/parallel_asset/description/schemas/profile.schema.json` (the skill's canonical v2 schema, with source/version recorded)
- Create: `source/parallel_asset/parallel_asset/profile.py`
- Modify: `source/parallel_asset/pyproject.toml`
- Create: `tests/test_parallel_asset_profile.py`

**Interfaces:**
- `load_profile() -> dict[str, object]` loads the canonical packaged profile at `description/profile.json`.
- `validate_profile(profile: Mapping[str, object]) -> None` raises `ValueError` with a field-specific message for invalid schema or semantic references.
- Profile v2 uses the skill's canonical fields for the closed-chain MJCF topology: canonical joint orders/groups, source limits/defaults/actuator limits/armature, root/body orders and roles, sites, tracking anchor, and nominal root height. Cross-field checks enforce order permutations, controlled-joint group partitioning, one resolved root, defaults/actuator records for controlled joints, and valid body references. URDF mapping/provenance are documented next to the profile because the schema has no model-reference or provenance fields.

- [x] **Step 1: Add tests** for valid profile loading, unknown joints/bodies/sites, duplicate motor names, passive joints listed as action joints, and missing closure constraints.
- [x] **Step 2: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_parallel_asset_profile.py`** and confirm failure before schema/profile/validator exist.
- [x] **Step 3: Copy the skill's profile schema with its `$schema` reference intact, minimally add the MJCF `ball` joint type, and implement the profile and validator**; derive semantic checks from the selected MJCF/URDF and canonical asset contract, not XML enumeration order. Keep source/model provenance in adjacent documentation, not the strict profile object.
- [x] **Step 4: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_parallel_asset_profile.py`**; confirm schema and model semantic validation pass.

### Task 4: Add the direct-motor AMP deployment contract

**Files:**
- Create: `source/parallel_asset/parallel_asset/deploy/schemas/deploy.schema.json` (the skill's canonical schema, with source/version recorded)
- Create: `source/parallel_asset/parallel_asset/deploy/amp_motor_flat/deploy.json`
- Create: `source/parallel_asset/parallel_asset/deploy.py`
- Modify: `source/parallel_asset/pyproject.toml`
- Create: `tests/test_parallel_asset_deploy.py`

**Interfaces:**
- `load_deploy(relative_path: str) -> dict[str, object]` loads and validates an explicitly selected deployment document; the initial file is `deploy/amp_motor_flat/deploy.json`.
- Deployment records Gym task ID, robot profile, closed-chain model, `step_dt`, the ordered 12 motor actions, action scale/offset convention, policy and critic observation groups/dimensions, AMP reference dimensions, and effective actuator gains in canonical joint order.

- [x] **Step 1: Add tests** asserting the schema-required fields and equality with the direct-motor task's effective ordering, dimensions, gains, action scale, and control rates.
- [x] **Step 2: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_parallel_asset_deploy.py`** and confirm failure before contract files exist.
- [x] **Step 3: Copy the skill's Draft 7 deployment schema with its `$schema` reference intact; implement the loader and populate values from the existing direct-motor task configuration and robot model.** The loader validates finite values, gain lengths, unique joint references, action/observation term shapes and transforms, and concatenation references.
- [x] **Step 4: Run `source ~/env_isaaclab_ea/bin/activate && pytest -q tests/test_parallel_asset_deploy.py`**; confirm altered joint order and gains are rejected.
- [x] **Step 5: Ensure asset metadata declares `jsonschema` as a runtime dependency** and both canonical schemas are included in built distributions.

### Task 5: Move training code, keep compatibility, and preserve registration

**Files:**
- Move: `src/parallel_training/tasks/` to `source/parallel_training/parallel_training/tasks/`
- Move/adapt: training-only `src/parallel_training` modules to `source/parallel_training/parallel_training/`
- Create/modify: `source/parallel_training/parallel_training/assets/` compatibility shims
- Modify: `source/parallel_training/pyproject.toml`
- Modify: `tests/test_registration.py`
- Modify: `tests/test_parallel_asset_imports.py`
- Modify: relevant task regression tests under `tests/`

**Interfaces:**
- Existing `parallel_training.tasks` imports and Gym IDs remain valid.
- Existing `parallel_training.assets.<module>` imports delegate to `parallel_asset` for migrated public modules.
- Training package imports the asset package; asset package remains independent.

- [x] **Step 1: Add/adjust failing compatibility tests** for existing import paths, installed task entry-point discovery, all current Gym IDs, action/observation dimensions, RSI contract, and AMP reference dimensions.
- [x] **Step 2: Run focused tests** and confirm packaging/import failures before migration.
- [x] **Step 3: Move task sources** and create thin legacy asset shims; update training package metadata so it alone exposes `parallel_training = parallel_training.tasks` in `isaaclab.tasks`; configure the direct-motor task to select `deploy/amp_motor_flat/deploy.json` explicitly.
- [x] **Step 4: Install both workspace distributions editable** in the configured Isaac Lab 3.0 EA environment and confirm task registration/config instantiation.
- [x] **Step 5: Run focused registration and task regression tests** and confirm task IDs, behavior contracts, dimensions, and import compatibility.

### Task 6: Migrate repository consumers and document provenance/install workflow

**Files:**
- Modify: `scripts/*.py` imports that currently use `parallel_training.assets`
- Modify: `sim2sim/mujoco_parallel_sim2sim.py`, `sim2sim/pyproject.toml`, `sim2sim/README.md` as needed
- Modify: `README.md`
- Create/modify: `source/parallel_asset/parallel_asset/description/ASSET_PROVENANCE.md`
- Create/move as needed: `source/parallel_asset/parallel_asset/retargeting/`
- Modify: tests referencing old resource locations or import paths

**Interfaces:**
- Repository scripts use the public `parallel_asset` API for model paths and robot joint contracts.
- Generic sim2sim tooling remains separately installable and consumes `parallel-asset`; robot-specific adapters live with the robot asset package.
- Robot-specific retargeting profiles, scale/offset resources, and adapters live under `parallel_asset/retargeting/`; generic algorithms and dataset parsers remain in the tool package.
- Documentation explains editable installation of both packages, model roles, profile/deploy validation, and source/license records with unresolved items called out.

- [x] **Step 1: Add an import/resource smoke test** for scripts and sim2sim from a non-repository cwd.
- [x] **Step 2: Run the smoke test** and identify stale paths/imports.
- [x] **Step 3: Migrate scripts and sim2sim consumers**, update both package dependencies, and document the two-package install flow and model distinction.
- [x] **Step 4: Record provenance** from repository history and available source records; label any unverified origin/license as unresolved, without inferring a source.
- [x] **Step 5: Run the smoke test** and relevant existing unit tests.

### Task 7: Integrate package-owned launchers and Docker workflow

**Files:**
- Create/adapt: `source/parallel_training/parallel_training/scripts/` train/play modules from existing repository scripts
- Modify: `scripts/train_parallel_newton.py`, `scripts/train_parallel_velocity_ea.py`, and play scripts to delegate to package-owned entry points
- Modify: existing Docker build/run/entrypoint files if this repository has a Docker workflow
- Modify: `README.md`
- Create/modify: `tests/test_training_entrypoints.py`

**Interfaces:**
- Training distribution exposes project-owned train/play commands with current argument behavior and config defaults.
- If a container workflow exists, it installs both sibling distributions editable, asset before training, and retains current mounts and environment activation.

- [x] **Step 1: Add tests** that resolve each declared train/play entry point and import its target without starting simulation.
- [x] **Step 2: Run entry-point tests** and confirm the package-owned launch targets are absent.
- [x] **Step 3: Add package entry points and adapt existing script wrappers** without changing CLI defaults.
- [x] **Step 4: Update `docker/Dockerfile` and `docker/container_entrypoint.sh`** to install both mounted distributions editable, asset before training, following the skill reference; preserve current mounts and dependency pins.
- [x] **Step 5: Run entry-point metadata checks** and inspect the container install commands.

### Task 8: Run end-to-end package validation and review workspace cleanliness

**Files:**
- Modify as needed: package metadata, resource inclusion, validators, documentation discovered during validation
- Test: existing and new unit/Kit-less test suites

**Interfaces:**
- Both distributions build independently and install together in the Isaac Lab EA environment.
- Validation does not launch a full training job or modify user datasets/checkpoints/logs.

- [x] **Step 1: Build both wheels and inspect installed resources** from an environment whose cwd is outside the repository.
- [x] **Step 2: Run schema/profile/deployment checks**, MJCF topology checks, task registration/config smoke, and relevant unit tests.
- [x] **Step 3: Decide whether a zero-action environment smoke is safe**; skip it when the shared GPU is occupied and record the reason.
- [x] **Step 4: Run the project lint/type checks** configured in the root pyproject where supported.
- [x] **Step 5: Inspect `git status --short` and diffs**; confirm no `data/` files were staged, copied, renamed, or modified and no training outputs were touched.
- [x] **Step 6: Report validation output and unresolved provenance facts**; do not commit unless separately requested.
