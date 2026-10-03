# Docker Training Support Design

## Goal

Make the `ParallelTraining-Amp-Parallel-Flat` task trainable from a reusable Docker setup based on `nvcr.io/nvidia/isaac-lab:3.0.0-rc1`. The setup must work across hosts without embedding one developer's filesystem paths or assuming the host user has UID/GID 1000.

## Scope

- Build a project image extending the specified Isaac Lab image.
- Install the exact `soulde/rsl_rl` revision pinned by this repository and install this task package so Isaac Lab discovers its task entry points.
- Provide a headless GPU smoke-test command and a normal AMP training command for `ParallelTraining-Amp-Parallel-Flat`.
- Keep motion data and training outputs outside the image. Configure their host locations per machine, and use stable container mount points.
- Preserve generated logs/checkpoints on the host, with files owned/writable by the invoking host user.
- Document NVIDIA Container Toolkit, EULA, HTTPS source access, per-machine configuration, and common permission/runtime checks.

## Proposed structure and runtime contract

Add a Dockerfile and a small host-side launcher; do not use Docker Compose. The launcher defaults the container UID/GID to the current user's `id -u` and `id -g` values (with optional runtime overrides), accepts motion-data and output paths as command-line arguments, and passes them directly to Docker. This avoids a machine-specific `.env` file and hard-coded host paths while keeping fixed container mount points.

The image derives from `nvcr.io/nvidia/isaac-lab:3.0.0-rc1`. The project package is installed into the Isaac Lab Python environment and registered through its existing `isaaclab.tasks` entry point. Before runtime, a host helper reuses a clean checkout at the exact `rsl-rl-lib` commit from `pyproject.toml`, or fetches that commit over HTTPS into a commit-keyed cache. A host lock prevents duplicate concurrent fetches, and each container mounts the shared checkout read-only at `/opt/rsl_rl`. The container installs the mounted source without dependencies into a container-local writable target so Python can import it and `importlib.metadata` can report its package version. No SSH agent, SSH login, or host Isaac Lab source checkout is used.

At runtime, the launcher uses `docker run --gpus all --user UID:GID`, passes the invoking host user's identity and the runtime EULA explicitly, and sets a writable container home/cache location that does not depend on UID 1000 or a matching passwd entry. Project source is baked into the image; motion data and output directories use caller-supplied host-side locations and fixed container-side paths. Motion data is read-only; output is writable and persisted on the host. The task runs headless.

## Data and security

- Do not include motion datasets, checkpoints, or run outputs in the build context/image.
- Do not hard-code host-specific absolute paths in committed runtime configuration; callers provide data/output locations to the launcher.
- Do not place GitHub credentials in Docker build args, environment variables, or image layers; access the pinned source over HTTPS on the host.
- Share one immutable commit-keyed host checkout among containers using read-only bind mounts; do not mutate the shared source from a container.
- Do not require a local `.env` file for host identity or data/output paths.
- Require explicit NVIDIA EULA acceptance at run time, rather than silently accepting it in the image.

## Verification

- Validate launcher arguments and Docker image build without altering existing host experiments.
- In the container, verify the Isaac Lab Python/runtime version, successful import/task registration, GPU visibility, motion dataset readability, writable `/tmp` cache, and writable output mount.
- Run a minimal AMP smoke training invocation with a small environment count and one iteration; confirm it exits successfully and writes a fresh checkpoint/log beneath the configured output mount.
- Verify UID/GID behavior using the current host identity and ensure optional UID/GID overrides work without rebuilding the project image; verify that launcher arguments become correct `docker run` options.
- After smoke succeeds, run the requested 4096-environment, 1000-iteration training job and verify completion before merging the feature branch into `develop`.

## Assumptions and constraints

- The target is the Isaac Lab 3.0.0-rc1 prebuilt image and headless training, not GUI/X11 support.
- The host has Docker Engine, Docker Buildx/BuildKit, NVIDIA Container Toolkit, GPU drivers compatible with the image, and access to NGC.
- The host has HTTPS access to the pinned `rsl_rl` source repository; any existing matching checkout is clean and safe to mount read-only.
- Users supply their own compatible AMP motion dataset and choose host directories through launcher arguments.
- Build and GPU smoke execution may require registry/repository access and a GPU; if unavailable, document the exact unverified portion rather than claiming it passed.
