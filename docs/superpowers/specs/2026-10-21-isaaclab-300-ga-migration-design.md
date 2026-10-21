# Isaac Lab 3.0.0 GA Host and Docker Migration

## Goal

Replace the host's Isaac Lab 2.x environment at `~/env_isaaclab` with a fresh Isaac Lab 3.0.0 GA environment, migrate this repository's runtime configuration to GA, update the project Docker image to the official GA base, and remove the EA environment after no processes depend on it.

## Current state

- `~/env_isaaclab` is Python 3.11 with Isaac Lab 2.x and occupies about 43 GB.
- `~/env_isaaclab_ea` is Isaac Lab 3.0 EA and occupies about 28 GB.
- Pueue task 709 and the sim2sim, TensorBoard, and reference Viser processes currently use the EA environment. They must remain undisturbed during migration.
- The repository's Python dependency sources and many launcher scripts point to `~/IsaacLab-EA` or `~/env_isaaclab_ea`.
- `docker/Dockerfile` and scripts use the RC1 image tag. There are four tagged RC1 images and three stopped containers based on an RC1 project image.
- The current project worktree has user changes and untracked data/artifacts; migration must preserve them.

## Design

1. Use the official Isaac Lab `v3.0.0` release in a fresh Python 3.12 environment at the existing `~/env_isaaclab` path. Do not upgrade the Python 3.11 environment in place. Preserve the old environment only as a rollback copy during replacement, then remove it after successful validation.
2. Update the repository's uv sources, dependency constraints, and launchers to use the GA checkout/environment. Keep task data, checkpoints, logs, and current source edits intact. Review the 3.0 migration changes that affect this task, especially quaternion ordering and `ProxyArray` data access, and fix only incompatibilities exposed by the project import and simulator smoke checks.
3. Change the project Docker base and image tag to `nvcr.io/nvidia/isaac-lab:3.0.0` and `parallel-training:isaac-lab-3.0.0`. Build and validate the GA project image first. Then remove every stopped container whose image uses an RC1 tag, followed by all four RC1-tagged images (`nvcr.io/nvidia/isaac-lab`, `parallel-training`, `robot-lab`, and `soulde/dr02-training`). Do not remove unrelated images or containers.
4. Validate Python/package versions, editable task package installation and task registration, then run a minimal simulator smoke check when the active GPU training job is no longer using the single GPU. Do not start a training run as part of migration.
5. Keep `~/env_isaaclab_ea` until Pueue task 709 and all identified EA-backed viewers exit. Then verify no remaining process has the EA interpreter or libraries open before deleting that environment. The EA source checkout is not included in the deletion request and is preserved.

## Compatibility and resource constraints

- Isaac Lab 3.0 GA uses Python 3.12 and includes API changes from EA/2.x. The migration must not assume EA dependency pins remain valid.
- The host has one GPU and 32 GB RAM. Do not run simulator smoke or image builds that consume the GPU while task 709 is active. Host disk currently has about 2.2 TB free.
- Keep RC1 Docker artifacts until the GA project image builds and its package/task-registration smoke succeeds; then remove the specifically identified RC1 containers and images at the user's request.
- No existing Pueue task, container, tmux session, log, dataset, or checkpoint is to be stopped or deleted by this migration.

## Acceptance criteria

- `~/env_isaaclab` reports Python 3.12 and Isaac Lab 3.0.0 GA.
- Both local task distributions install editable and the project's Isaac Lab task entry points register in the GA environment.
- Repository launch/configuration paths no longer direct new work to EA or RC1.
- The project GA Docker image builds from the official `3.0.0` base and the container package/task-registration smoke succeeds; all RC1-tagged images and RC1-based stopped containers are then removed.
- A minimal simulator smoke succeeds after the current training releases the GPU.
- `~/env_isaaclab_ea` is deleted only after no active process uses it; the EA source checkout and all training outputs remain preserved.
