# Portable Docker Training Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train `ParallelTraining-Amp-Parallel-Flat` in a portable headless GPU container based on Isaac Lab 3.0.0-rc1.

**Architecture:** Extend the official Isaac Lab image with the exact locked private `rsl_rl` fork and this task package. A host launcher uses Docker CLI directly, passing the current UID/GID and caller-selected motion/output paths to `docker run`; data is read-only, outputs persist on the host, and the NVIDIA EULA is accepted explicitly at runtime. Do not use Docker Compose.

**Tech Stack:** Docker BuildKit and CLI, Bash, Isaac Lab CLI, NVIDIA Container Toolkit.

**Spec:** `docs/superpowers/specs/2026-10-02-docker-training-support-design.md`

## Global Constraints

- Base image: `nvcr.io/nvidia/isaac-lab:3.0.0-rc1`.
- Install the exact private `soulde/rsl_rl` revision pinned in `pyproject.toml`/`uv.lock` using BuildKit SSH forwarding; never bake credentials into image layers.
- Default UID/GID to the invoking user's `id -u` and `id -g`; allow runtime overrides without rebuilding.
- Do not hard-code host-specific absolute paths or include datasets, checkpoints, or outputs in the image/build context.
- Motion data is mounted read-only; output files must be writable and persist on the host.
- Require explicit runtime EULA acceptance; run training headless.
- Host build prerequisite: Docker Engine and Docker Buildx/BuildKit for `buildx --check` and SSH forwarding.
- Smoke-test only; do not launch a full training run.

## Review Focus

- Host paths containing spaces or relative paths must resolve to valid Docker volume arguments (launcher argument parsing and canonicalization test in Task 2).
- Host UID/GID values other than 1000 must own created output files without requiring an `/etc/passwd` entry (Docker run identity test in Task 2 and smoke check in Task 4).
- Missing SSH-agent access to the private fork must fail the build clearly without placing credentials in layers (Docker build/secret review in Task 1).
- Missing EULA acceptance or motion data must fail before training starts with actionable errors (launcher validation test in Task 2).
- A motion directory must be readable but not writable from the container, and generated outputs must remain visible on the host (Docker volume argument check in Task 2 and smoke check in Task 4).

---

### Task 1: Build a reproducible project image

**Files:**
- Create: `docker/Dockerfile`
- Create: `.dockerignore`

**Interfaces:**
- Consumes: pinned fork revision from `pyproject.toml` and `uv.lock`; project package metadata from `pyproject.toml`.
- Produces: image target `parallel-training:isaac-lab-3.0.0-rc1`, containing the task package and locked RSL-RL code in the base image's Isaac Lab Python environment.

- [ ] **Step 1: Define Docker build context exclusions**

Add `.dockerignore` entries for `.git`, `.venv`, local `.env*`, logs, datasets/motions, checkpoints, caches, and Python/test caches. Keep source, `pyproject.toml`, and required package metadata in context.

- [ ] **Step 2: Add the derived Dockerfile**

Use `nvcr.io/nvidia/isaac-lab:3.0.0-rc1` as `FROM`. Copy the project into a fixed `/workspace/parallel_training` path. Use BuildKit `RUN --mount=type=ssh` to fetch the exact `rsl-rl-lib` revision from the fork, then install it and the project package with the Isaac Lab image's Python using `--no-deps` so the base runtime dependencies are retained. Configure a writable `/tmp`-based home/cache path and environment for headless execution; do not set `ACCEPT_EULA` in the image.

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

Create shell tests that assert: help lists all three subcommands; missing motion/output arguments and a non-existent motion directory fail; missing explicit `ACCEPT_EULA=Y` fails before Docker invocation; relative paths containing spaces are accepted and canonicalized; output directories are created; default UID/GID come from `id`, with optional overrides honored. Stub `docker` through a temporary `PATH` to assert `docker run` receives the resolved paths, `--gpus all`, UID/GID, read-only motion mount, writable output mount, and expected task command without starting a container.

- [ ] **Step 2: Run launcher tests and verify they fail**

Run: `bash tests/test_docker_launcher.sh`
Expected: FAIL because the launcher is not present.

- [ ] **Step 3: Define direct Docker build and run invocations**

No Compose file is used. Confirm the launcher can pass BuildKit SSH forwarding to `docker buildx build --ssh default --load` and launch a headless container with `docker run --rm --gpus all --user UID:GID`. Bind motion data read-only at `/motion`, set `PARALLEL_AMP_MOTION_DIR=/motion`, and bind the caller's output path read-write at `/workspace/parallel_training/logs`. Do not mount host source or private credentials at runtime.

- [ ] **Step 4: Implement the Bash launcher**

Implement `scripts/docker_train.sh` with `build`, `smoke`, and `train` subcommands. `build` takes no motion/output paths; run `docker buildx build --ssh default --load --tag parallel-training:isaac-lab-3.0.0-rc1 --file docker/Dockerfile .`. The runtime subcommands require `--motion-dir` and `--output-dir`, accept optional `--uid`/`--gid` overrides, and `train` forwards arguments following `--`. Validate EULA acceptance before runtime commands and canonicalize paths (including spaces), create the output directory, and require the motion directory to exist. Run the image with `docker run --rm --gpus all --user "$uid:$gid"`, forwarding runtime EULA variables and mounting motion read-only to `/motion` and outputs read-write to `/workspace/parallel_training/logs`. Smoke must execute `isaaclab train --rl_library rsl_rl --task ParallelTraining-Amp-Parallel-Flat --num_envs 1 --max_iterations 1` with a unique smoke run name. Train forwards caller-provided training arguments and never starts implicitly from `build`.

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
- Produces: documented prerequisites, private-fork BuildKit SSH setup, EULA acceptance, path/UID behavior, smoke invocation, training invocation, and troubleshooting guidance.

- [ ] **Step 1: Document prerequisites and commands**

Add a focused Docker section with Docker Buildx/BuildKit, NVIDIA Container Toolkit/NGC prerequisites, SSH-agent setup for the private fork, explicit `ACCEPT_EULA=Y`, examples passing motion/output paths and forwarded training arguments, smoke before training, and confirmation that those paths persist on the host. Explain automatic UID/GID detection and overrides. State that the launcher uses Docker CLI directly and requires no Compose file. Do not include this host's absolute paths or suggest mounting a developer-specific Isaac Lab checkout.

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

Before build/smoke, inspect `nvidia-smi`, `free -h`, `pueue status`, Docker availability, Docker Buildx/BuildKit, and NVIDIA Container Toolkit. Do not start GPU work if another GPU-heavy job is running; do not stop or alter existing jobs. Confirm NGC access, an available SSH agent with private-fork access, EULA acceptance, and a compatible motion directory.

- [ ] **Step 2: Build the derived image**

Run the documented launcher build command with the user's SSH agent. Expected: build completes from the pinned dependencies and no secrets/data/output enter the image.

- [ ] **Step 3: Run the one-environment AMP smoke test**

Run the documented smoke command with the compatible motion directory and a new output directory. Expected: task registration succeeds, CUDA is visible, one training iteration completes, and a new log/checkpoint is written to the host output path.

- [ ] **Step 4: Verify host ownership and final repository state**

Check the created output ownership against the invoking UID/GID, inspect the exact container command/log path, run `git status --short --branch`, and confirm no dataset, checkpoint, or generated log was added to the repository.

- [ ] **Step 5: Commit any narrowly scoped verification fix**

If fixes were necessary, rerun the owning task's tests and commit only those files with a focused message. Otherwise, make no extra commit.
