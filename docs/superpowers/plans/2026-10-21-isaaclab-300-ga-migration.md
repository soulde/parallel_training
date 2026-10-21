# Isaac Lab 3.0.0 GA Migration Execution Plan

**Goal:** Replace the host Isaac Lab 2.x environment with GA at `~/env_isaaclab`, update the project container to GA, and remove EA only after its consumers exit.

## Ordered work

1. Pull `nvcr.io/nvidia/isaac-lab:3.0.0`; verify the local tag and version metadata. Only after the pull completes, remove the three stopped RC1 project containers and all four RC1-tagged images identified in the design spec.
2. Preserve the current dirty workspace and all run outputs. Prepare a clean official `v3.0.0` Isaac Lab checkout alongside existing source directories. Replace `~/env_isaaclab` with a fresh Python 3.12 GA environment. Keep `~/env_isaaclab_ea` until its active consumers exit.
3. Update project dependency sources, version constraints, Docker files/scripts, and environment launch paths for GA. Inspect task code against the GA migration guide and make compatibility fixes required for installation, task registration, and a minimal simulator smoke.
4. Verify Python/Isaac Lab versions, editable package installation, task registration, and Docker base/image metadata. Run simulator smoke only after the active training job releases the GPU. Do not launch training.
5. Recheck Pueue and processes. Once task 709 and all EA-backed viewers have exited, remove `~/env_isaaclab_ea`; keep the EA source checkout, logs, datasets, checkpoints, and non-RC Docker artifacts.

## Guardrails

- Never stop or alter task 709 or its viewer processes as part of this migration.
- Pull the official GA Docker image before removing RC1 Docker artifacts.
- Remove only the RC1 containers/images enumerated in the design spec.
- Do not overwrite or clean uncommitted project files, data, logs, or checkpoints.
- Use the one-GPU and 32-GB-RAM budget; avoid simulator verification while training runs.

## Verification evidence

- `docker image inspect nvcr.io/nvidia/isaac-lab:3.0.0` reports the pulled GA tag before RC cleanup.
- New environment reports Python 3.12 and Isaac Lab 3.0.0; project distributions and task entry point import successfully.
- GA project image builds and exposes the expected Isaac Lab 3.0.0 base.
- Minimal task/simulator smoke completes after GPU availability; EA is removed only after process checks show no consumer.
