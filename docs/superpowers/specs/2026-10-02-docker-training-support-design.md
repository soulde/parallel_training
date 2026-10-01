# Docker Training Support Design

## Goal

Make the `ParallelTraining-Amp-Parallel-Flat` task trainable from a reusable Docker setup based on `nvcr.io/nvidia/isaac-lab:3.0.0-rc1`. The setup must work across hosts without embedding one developer's filesystem paths or assuming the host user has UID/GID 1000.

## Scope

- Build a project image extending the specified Isaac Lab image.
- Install the exact private `soulde/rsl_rl` revision pinned by this repository and install this task package so Isaac Lab discovers its task entry points.
- Provide a headless GPU smoke-test command and a normal AMP training command for `ParallelTraining-Amp-Parallel-Flat`.
- Keep motion data and training outputs outside the image. Configure their host locations per machine, and use stable container mount points.
- Preserve generated logs/checkpoints on the host, with files owned/writable by the invoking host user.
- Document NVIDIA Container Toolkit, EULA, private repository access, per-machine configuration, and common permission/runtime checks.

## Proposed structure and runtime contract

Add a Dockerfile and a small host-side launcher; do not use Docker Compose. The launcher defaults the container UID/GID to the current user's `id -u` and `id -g` values (with optional runtime overrides), accepts motion-data and output paths as command-line arguments, and passes them directly to Docker. This avoids a machine-specific `.env` file and hard-coded host paths while keeping fixed container mount points.

The image derives from `nvcr.io/nvidia/isaac-lab:3.0.0-rc1`. During build, BuildKit SSH forwarding provides temporary read access to the private `rsl_rl` fork at the exact locked commit; credentials must not be copied into image layers. The project package is installed into the Isaac Lab Python environment and registered through its existing `isaaclab.tasks` entry point. No Isaac Lab source checkout is mounted from the host.

At runtime, the launcher uses `docker run --gpus all --user UID:GID`, passes the invoking host user's identity and the runtime EULA explicitly, and sets a writable container home/cache location that does not depend on UID 1000 or a matching passwd entry. Project source is baked into the image; motion data and output directories use caller-supplied host-side locations and fixed container-side paths. Motion data is read-only; output is writable and persisted on the host. The task runs headless.

## Data and security

- Do not include motion datasets, checkpoints, or run outputs in the build context/image.
- Do not hard-code host-specific absolute paths in committed runtime configuration; callers provide data/output locations to the launcher.
- Do not place GitHub credentials in Docker build args, environment variables baked into the image, or image layers; use BuildKit SSH forwarding for the private dependency.
- Do not require a local `.env` file for host identity or data/output paths.
- Require explicit NVIDIA EULA acceptance at run time, rather than silently accepting it in the image.

## Verification

- Validate launcher arguments and Docker image build without altering existing host experiments.
- In the container, verify the Isaac Lab Python/runtime version, successful import/task registration, GPU visibility, motion dataset readability, writable `/tmp` cache, and writable output mount.
- Run a minimal AMP smoke training invocation with a small environment count and one iteration; confirm it exits successfully and writes a fresh checkpoint/log beneath the configured output mount.
- Verify UID/GID behavior using the current host identity and ensure optional UID/GID overrides work without rebuilding the project image; verify that launcher arguments become correct `docker run` options.
- Do not start a full training run as part of Docker-support implementation.

## Assumptions and constraints

- The target is the Isaac Lab 3.0.0-rc1 prebuilt image and headless training, not GUI/X11 support.
- The host has Docker Engine, Docker Buildx/BuildKit, NVIDIA Container Toolkit, GPU drivers compatible with the image, and access to NGC.
- A user building the image has SSH access to the private pinned `rsl_rl` repository through an available SSH agent/key.
- Users supply their own compatible AMP motion dataset and choose host directories through launcher arguments.
- Build and GPU smoke execution may require registry/private-repository access and a GPU; if unavailable, document the exact unverified portion rather than claiming it passed.
