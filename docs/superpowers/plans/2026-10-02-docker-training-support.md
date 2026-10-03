# Portable Docker Training Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train `ParallelTraining-Amp-Parallel-Flat` in a portable headless GPU container based on Isaac Lab 3.0.0-rc1.

**Architecture:** Extend the official Isaac Lab image with this task package. A host helper reuses a clean checkout of the exact locked `rsl_rl` commit or fetches it over HTTPS into a commit-keyed, locked shared cache. Containers bind-mount that checkout read-only and install it without dependencies into a container-local writable target, preserving distribution metadata. A host launcher uses Docker CLI directly, passing the current UID/GID and caller-selected motion/output paths to `docker run`; data is read-only, outputs persist on the host, and the NVIDIA EULA is accepted explicitly at runtime. Do not use Docker Compose or SSH.

**Tech Stack:** Docker BuildKit and CLI, Bash, Isaac Lab CLI, NVIDIA Container Toolkit.

**Spec:** `docs/superpowers/specs/2026-10-02-docker-training-support-design.md`

## Global Constraints

- Base image: `nvcr.io/nvidia/isaac-lab:3.0.0-rc1`.
- Use the exact `soulde/rsl_rl` revision pinned in `pyproject.toml`/`uv.lock`; share the read-only host checkout between containers and preserve Python distribution metadata in each container.
- Default UID/GID to the invoking user's `id -u` and `id -g`; allow runtime overrides without rebuilding.
- Do not hard-code host-specific absolute paths or include datasets, checkpoints, or outputs in the image/build context.
- Motion data is mounted read-only; output files must be writable and persist on the host.
- Require explicit runtime EULA acceptance; run training headless.
- Host build prerequisite: Docker Engine and Docker Buildx/BuildKit; host Git and `flock` are needed only when the pinned source is not already available as a clean checkout.
- Run a smoke test, then 4096 environments for 1000 iterations, and merge to `develop` only after success.

## Review Focus

- Host paths containing spaces or relative paths must resolve to valid Docker volume arguments (launcher argument parsing and canonicalization test in Task 2).
- Host UID/GID values other than 1000 must own created output files without requiring an `/etc/passwd` entry (Docker run identity test in Task 2 and smoke check in Task 4).
- A missing host checkout must fetch the exact HTTPS-pinned revision once under a lock; multiple launchers must safely reuse it (Task 2 source-preparation tests).
- Missing EULA acceptance or motion data must fail before training starts with actionable errors (launcher validation test in Task 2).
- A motion directory must be readable but not writable from the container, and generated outputs must remain visible on the host (Docker volume argument check in Task 2 and smoke check in Task 4).

---

### Task 1: Build a reproducible project image

**Files:**
- Create: `docker/Dockerfile`
- Create: `.dockerignore`

**Interfaces:**
- Consumes: project package metadata from `pyproject.toml`.
- Produces: image target `parallel-training:isaac-lab-3.0.0-rc1`, containing the task package in the base image's Isaac Lab Python environment.

- [ ] **Step 1: Define Docker build context exclusions**

Add `.dockerignore` entries for `.git`, `.venv`, local `.env*`, logs, datasets/motions, checkpoints, caches, and Python/test caches. Keep source, `pyproject.toml`, and required package metadata in context.

- [ ] **Step 2: Add the derived Dockerfile**

Use `nvcr.io/nvidia/isaac-lab:3.0.0-rc1` as `FROM`. Copy the project into a fixed `/workspace/parallel_training` path and install this project package with the Isaac Lab image's Python using `--no-deps`. Do not install `rsl_rl` in the image: the host checkout is bind-mounted at runtime and installed into a writable per-container target by the container entrypoint. Configure a writable `/tmp`-based home/cache path and environment for headless execution; do not set `ACCEPT_EULA` in the image.

- [ ] **Step 3: Verify Dockerfile safety and syntax**

Run: `docker buildx build --check -f docker/Dockerfile .`
Expected: Dockerfile checks pass; inspect the Dockerfile and context exclusions to confirm no credentials, datasets, or outputs are copied.

- [ ] **Step 4: Commit the image foundation**

```bash
git add .dockerignore docker/Dockerfile
git commit -m "feat(docker): add Isaac Lab training image"
```

### Task 2: Add portable Docker CLI launcher

**Files:**
- Create: `scripts/docker_train.sh`
- Test: `tests/test_docker_launcher.sh`

**Interfaces:**
- Consumes: image target `parallel-training:isaac-lab-3.0.0-rc1` from Task 1.
- Produces: `scripts/docker_train.sh build`, `scripts/docker_train.sh smoke --motion-dir PATH --output-dir PATH`, and `scripts/docker_train.sh train --motion-dir PATH --output-dir PATH -- [training args]`, all using the Docker CLI directly.

- [ ] **Step 1: Write launcher contract tests**

Create shell tests that assert: help lists all three subcommands; missing motion/output arguments and a non-existent motion directory fail; missing explicit `ACCEPT_EULA=Y` fails before Docker invocation; relative paths containing spaces are accepted and canonicalized; output directories are created; default UID/GID come from `id`, with optional overrides honored. Stub `docker` through a temporary `PATH` to assert `docker run` receives the resolved paths, `--gpus all`, UID/GID, read-only motion and `rsl_rl` mounts, writable output mount, and expected task command without starting a container. Separately test clean checkout reuse and concurrent, commit-keyed cache preparation.

- [ ] **Step 2: Run launcher tests and verify they fail**

Run: `bash tests/test_docker_launcher.sh`
Expected: FAIL because the launcher is not present.

- [ ] **Step 3: Define direct Docker build and run invocations**

No Compose file or SSH access is used. The launcher runs `docker buildx build --load` and launches a headless container with `docker run --rm --gpus all --user UID:GID`. Bind motion data read-only at `/motion`, `rsl_rl` read-only at `/opt/rsl_rl`, set `PARALLEL_AMP_MOTION_DIR=/motion`, and bind the caller's output path read-write at `/workspace/parallel_training/logs`.

- [ ] **Step 4: Implement the Bash launcher**

Implement `scripts/prepare_docker_rsl_rl.sh` to read the URL and full commit from `pyproject.toml`, reuse a clean matching `~/rsl_rl` (or caller-selected checkout), and otherwise fetch into a revision-keyed XDG cache under a `flock` lock. Implement `docker/container_entrypoint.sh` to stage the read-only source in a disposable container-local directory (excluding `.git`, `.venv`, tests, and docs), install it with `/isaac-sim/python.sh -m pip install --no-deps --target` into a per-container writable cache, remove staging files, locate the image's single matching `omni.usd.libs` extension, prepend its Python and shared-library directories (and the rsl_rl target) to their respective search paths, then invoke `/workspace/isaaclab/isaaclab.sh` so the base image configures Kit. This keeps shared host source immutable, preserves metadata per container, and ensures the USD Python modules match Kit's extensions. Implement `scripts/docker_train.sh` with `build`, `smoke`, and `train` subcommands. `build` takes no motion/output paths; run `docker buildx build --load --tag parallel-training:isaac-lab-3.0.0-rc1 --file docker/Dockerfile .`. Runtime subcommands require `--motion-dir` and `--output-dir`, accept optional `--uid`/`--gid` overrides, and `train` forwards arguments following `--`. Validate EULA acceptance before runtime commands and canonicalize paths (including spaces), create the output directory, and require the motion directory to exist. Run the image with `docker run --rm --gpus all --user "$uid:$gid"`, forwarding runtime EULA variables and mounting motion and source read-only and outputs read-write. Smoke runs the Isaac Lab CLI train command for `ParallelTraining-Amp-Parallel-Flat` with one environment and one iteration plus a unique smoke run name. Train forwards caller-provided training arguments and never starts implicitly from `build`.

- [ ] **Step 5: Run launcher contract tests**

Run: `bash tests/test_docker_launcher.sh`
Expected: PASS without contacting Docker or starting GPU work.

Expected: shell contract tests cover all `docker buildx build` and `docker run` parameters; the tests do not contact the Docker daemon or start GPU work.

- [ ] **Step 6: Commit the launcher workflow**

```bash
git add scripts/docker_train.sh tests/test_docker_launcher.sh
git commit -m "feat(docker): add portable train and smoke commands"
```

### Task 3: Document build, smoke, and training workflow

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: launcher commands from Task 2.
- Produces: documented prerequisites, pinned-source HTTPS preparation and sharing, EULA acceptance, path/UID behavior, smoke invocation, training invocation, and troubleshooting guidance.

- [ ] **Step 1: Document prerequisites and commands**

Add a focused Docker section with Docker Buildx/BuildKit, NVIDIA Container Toolkit/NGC prerequisites, host HTTPS access to the pinned fork, explicit `ACCEPT_EULA=Y`, examples passing motion/output paths and forwarded training arguments, smoke before training, and confirmation that those paths persist on the host. Explain shared commit-keyed source caching, read-only source mounts, automatic UID/GID detection and overrides. State that the launcher uses Docker CLI directly and requires no Compose file or SSH. Do not include this host's absolute paths or suggest mounting a developer-specific Isaac Lab checkout.

- [ ] **Step 2: Verify documentation examples against launcher help**

Run: `scripts/docker_train.sh --help`
Expected: command names and flags match the README examples.

Run: `git diff --check`
Expected: no whitespace errors.

- [ ] **Step 3: Commit Docker usage documentation**

```bash
git add README.md
git commit -m "docs: explain portable Docker training workflow"
```

### Task 4: Build and run the AMP smoke test

**Files:**
- No source changes unless verification exposes a defect; fix defects in the owning task files and add a regression test there.

**Interfaces:**
- Consumes: image, launcher, and instructions from Tasks 1-3.
- Produces: verified image build and a one-iteration AMP checkpoint/log in the caller-provided output directory.

- [ ] **Step 1: Check host resources and external prerequisites**

Before build/smoke/training, inspect `nvidia-smi`, `free -h`, `pueue status`, Docker availability, Docker Buildx/BuildKit, and NVIDIA Container Toolkit. Do not start GPU work if another GPU-heavy job is running; do not stop or alter existing jobs. Confirm NGC and host HTTPS access, reuse or prepare the exact pinned source, EULA acceptance, and a compatible motion directory.

- [ ] **Step 2: Build the derived image**

Run the documented launcher build command without SSH. Expected: build completes and no source checkout, credentials, data, or outputs enter the image.

- [ ] **Step 3: Run the one-environment AMP smoke test**

Run the documented smoke command with the compatible motion directory and a new output directory. Expected: task registration succeeds, CUDA is visible, one training iteration completes, and a new log/checkpoint is written to the host output path.

- [ ] **Step 4: Verify host ownership and final repository state**

Check the created output ownership against the invoking UID/GID, inspect the exact container command/log path, run `git status --short --branch`, and confirm no dataset, checkpoint, or generated log was added to the repository.

- [ ] **Step 5: Run the requested training and merge**

After smoke succeeds and fresh resource checks show the GPU is available, submit 4096 environments for 1000 iterations to Pueue with a unique output directory. Verify the stored command, initial startup log, and final exit/checkpoint. If successful, run the project suite on the feature branch, commit any focused fixes, merge locally into `develop`, and rerun the suite on the merged result. Never retry unchanged after OOM or terminate unrelated jobs.
