# parallel_training

Development workspace for the installable `parallel-asset` and `parallel_training` Isaac Lab packages.

The registered tasks are:

- `ParallelTraining-Amp-Parallel-Flat`
- `ParallelTraining-Amp-Parallel-Newton-Flat`
- `ParallelTraining-Amp-Parallel-Rough`
- `ParallelTraining-Amp-Parallel-Motor-Flat`
- `ParallelTraining-Amp-Parallel-Motor-Rough`
- `ParallelTraining-Velocity-Parallel`

Both AMP task variants use the packaged closed-chain MJCF so Newton/MJWarp imports the four ankle loop
constraints. The serial AMP task retains its 12-joint passive-ankle contract; the direct-motor AMP task
uses the explicit 12-motor order and deployment contract under `parallel_asset`.

The ankle Jacobian now comes from the MJCF rod-length constraints. See
[ankle kinematics](docs/ankle_kinematics.md) for its derivation, mirror conventions,
numerical forward kinematics and independent MuJoCo verification commands.

The asset package exposes canonical contracts through `parallel_asset.joints`,
`parallel_asset.profile.load_profile()`, and
`parallel_asset.deploy.load_deploy("deploy/amp_motor_flat/deploy.json")`. The direct-motor task config selects this
deployment file explicitly; it records the 12-motor order, 50 Hz control period, command ranges, observation
dimensions, and position-actuator gains.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and create an environment for repository
development tools:

```bash
uv sync --group dev
```

Isaac Lab and RSL-RL are supplied by the target simulator environment and local RSL-RL checkout. For Isaac Lab
3.0 GA, `scripts/setup_isaaclab_ga_host.sh` installs this project into the simulator environment. Set
`ISAACLAB_GA_SRC`, `ISAACLAB_GA_ENV`, and `RSL_RL_SRC` if the defaults (`$HOME/IsaacLab`,
`$HOME/env_isaaclab`, and `$HOME/rsl_rl`) do not match your machine:

```bash
scripts/setup_isaaclab_ga_host.sh
source "${ISAACLAB_GA_ENV:-$HOME/env_isaaclab}/bin/activate"
```

For an existing compatible environment, activate it and install the project distributions editable without resolving
their simulator dependencies:

```bash
source <isaaclab-environment>/bin/activate
python -m pip install --no-deps --editable <rsl-rl-checkout>
python -m pip install --no-deps --editable src/parallel_asset
python -m pip install --no-deps --editable src/parallel_training
```

The root `uv` project manages repository tooling only. It does not select an Isaac Lab checkout or alter the simulator
environment. Install optional physics/rendering backends using the target Isaac Lab environment's installation workflow.

After activation, the installed `isaaclab.tasks` entry point discovers the tasks automatically.

## Run the generated tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
python scripts/list_envs.py --show_presets

# Exercise an environment without a trained policy
isaaclab zero_agent --task <TASK_NAME> --num_envs 16
isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

For AMP, point the runner at a target-compatible local motion directory or ModelScope dataset before training. The
updated local RSL-RL checkout resolves `modelscope://owner/repo` (or a ModelScope dataset page URL) and caches its
`.npz` files through `modelscope-hub`:

```bash
export PARALLEL_AMP_MOTION_DIR=modelscope://owner/repo
# Optional: keep RSI reset poses separate from expert AMP transitions.
export PARALLEL_AMP_RSI_MOTION_DIR=/absolute/path/to/rsi_pose_npz
isaaclab train --rl_library rsl_rl --task ParallelTraining-Amp-Parallel-Flat
```

`motion_dir` also accepts a ModelScope or Hugging Face repository URL. Set it directly in
`RslRlAmpAlgorithmCfg`, or use the environment variable override shown above:

```python
motion_dir = "modelscope://soulde/parallel-ball45-mujoco-limited-ramped-20261019"
# Or: "huggingface://<owner>/<repo>"
```

The repository snapshot is cached by the corresponding Hub client and only `.npz` files are downloaded.
These shorthand forms default to dataset repositories. Full HTTPS URLs are also accepted and can point to
either model or dataset repositories. Private repositories use the credentials already configured with
`modelscope login` or `hf auth login`. `rsi_motion_dir` supports the same URL forms.

The task uses the `named-joints-v1` variable-DOF NPZ format with WXYZ quaternions, joint names/types,
and separate position/velocity offsets. AMP selects the 12 policy joints; RSI selects all 20 robot joints,
including rocker motors and rod ball joints. Key body points must already exist in the exported body arrays.
No target-compatible motion dataset is bundled with this repository.
`PARALLEL_AMP_RSI_MOTION_DIR` may contain a one-frame compatible NPZ and does not contribute expert transitions.
The following zero-pose utility is for the legacy scalar-joint dataset format, not the variable-DOF export:

```bash
python scripts/create_zero_pose_rsi_dataset.py \
  --reference-motion /path/to/parallel_npz/example.npz \
  --output-dir /path/to/zero_pose_rsi
```

RSI exposes a fixed dictionary through `agent.sample_rsi(env_ids)`:
`root_pos`, `root_quat`, `root_lin_vel`, `root_ang_vel`, `joint_pos`, and `joint_vel`.
Root velocities use the world frame; root and ball-joint quaternions use WXYZ.
`agent.get_rsi_joint_layout()` supplies immutable tuple-valued joint names, types, position/velocity offsets,
and the quaternion convention. The runner registers this layout once before its first RSI reset.
The task only adjusts the terrain spawn position and writes the supplied state to Newton, converting quaternions
to XYZW at that boundary. It does not solve, filter, or validate physical closed-chain feasibility during training;
that is the dataset preparation stage's responsibility. Interface shape/type checks remain enabled.

## Docker training (Isaac Lab 3.0.0-rc1)

The project provides a headless Docker workflow based on `nvcr.io/nvidia/isaac-lab:3.0.0-rc1`. The host needs Docker
Engine, Docker Buildx/BuildKit, NVIDIA Container Toolkit, a compatible NVIDIA driver, and access to the NGC image.
This workflow uses Docker CLI directly; it does not require Compose. Run the commands below from the repository root.

The launcher builds the task image without SSH. Before smoke or training, it reads the exact `rsl-rl-lib` Git URL and
commit pinned in `pyproject.toml`, then reuses a clean matching `~/rsl_rl` checkout if available. Otherwise, it fetches
that commit over HTTPS into `${XDG_CACHE_HOME:-~/.cache}/parallel_training/rsl_rl/<commit>`. A host-side lock protects
first-time setup so concurrent launches share one checkout. The source is bind-mounted read-only into each container;
each container installs it without dependencies into its own writable temporary target so both Python imports and
Isaac Lab's distribution-version check work. The image installs the standalone MJCF importer and registers its
schema paths before USD initialization. Newton uses the standalone `usd-exchange` runtime; the entrypoint does not
inject Kit USD modules or shared libraries. No SSH login or agent is used.

Build the image with Docker Buildx:

```bash
scripts/docker_train.sh build
```

The image includes this task package and its registration, so no host Isaac Lab source checkout or runtime project
mount is needed. Only the pinned `rsl_rl` checkout, motion data, and outputs are mounted at runtime; source and motion
mounts are read-only.

On another Linux NVIDIA host, clone this repository's `develop` branch, build the image, and provide your motion
directory. No host Python environment, Isaac Lab checkout, `.env` file, or fixed host username is required.
The launcher defaults to the current user's UID/GID; the output directory must be writable by that user. Private
repository access is handled by host Git credentials, not by container SSH. `ACCEPT_EULA=Y` also supplies
`OMNI_KIT_ACCEPT_EULA=YES` unless explicitly overridden.

Transfer the **training-compatible NPZ** directory as well as the repository: canonical `joint_names`, `joint_pos`,
and `joint_vel` must follow the configured 12-joint AMP reference order, and body arrays must include the toe marker
entries expected by AMP. Raw retargeting exports with actual motor joints in those canonical fields are not directly interchangeable.
Data and checkpoints are intentionally excluded from the image and Git. For full expert RSI, omit
`--rsi-motion-dir` so AMP and RSI use the same validated motion directory.

```bash
scripts/docker_train.sh build
bash tests/test_docker_usd_schema.sh
ACCEPT_EULA=Y scripts/docker_train.sh smoke --motion-dir ../motions/parallel_npz --output-dir ./runs/smoke
ACCEPT_EULA=Y scripts/docker_train.sh train --motion-dir ../motions/parallel_npz --output-dir ./runs/4096x100 \
  -- --num_envs 4096 --max_iterations 100 --seed 42 --device cuda:0
```

Run the minimal GPU smoke before training. Provide a motion directory available on the Docker host and a new output
directory; motion files are mounted read-only, while logs and checkpoints are written to the host output directory:

```bash
MOTION_DIR=../motions/parallel_npz
RSI_MOTION_DIR=../motions/zero_pose_rsi
OUTPUT_DIR=./runs/docker-amp-smoke
ACCEPT_EULA=Y scripts/docker_train.sh smoke \
  --motion-dir "$MOTION_DIR" \
  --rsi-motion-dir "$RSI_MOTION_DIR" \
  --output-dir "$OUTPUT_DIR"
```

Once smoke succeeds, start AMP training with the same task and a fresh output directory:

```bash
MOTION_DIR=../motions/parallel_npz
RSI_MOTION_DIR=../motions/zero_pose_rsi
OUTPUT_DIR=./runs/docker-amp-training
ACCEPT_EULA=Y scripts/docker_train.sh train \
  --motion-dir "$MOTION_DIR" \
  --rsi-motion-dir "$RSI_MOTION_DIR" \
  --output-dir "$OUTPUT_DIR" \
  -- --num_envs 4096 --max_iterations 1000
```

The launcher maps the current host user's UID/GID automatically so output files remain writable by that user; use
`--uid` and `--gid` only when you intentionally need to override them. It also forwards `OMNI_KIT_ACCEPT_EULA` when
that variable is already set in your shell. Set `ACCEPT_EULA=Y` explicitly for runtime to accept the NVIDIA container
EULA. Do not run the launcher through `sudo`, which would map output ownership to root.

If the launcher cannot fetch the pinned `soulde/rsl_rl` commit, verify host HTTPS access to GitHub and inspect the
revision in `pyproject.toml`. A mismatched or modified `~/rsl_rl` checkout is left untouched; the launcher uses the
commit-specific cache instead. If the container cannot access the GPU, verify that `docker run --gpus all` works with
the host's NVIDIA Container Toolkit.

The initial velocity policy interface smoke test can be run inside the activated Isaac Lab environment:

```bash
source <isaaclab-environment>/bin/activate
OMNI_KIT_ACCEPT_EULA=YES python scripts/smoke_parallel_velocity.py \
  --visualizer none --num_envs 1 --steps 3 --device cuda:0
```

It checks the 45-dimensional policy observation and 12-joint action contract
without starting a training run.

Use `physics=<PRESET>` to select one of the presets shown by `list_envs.py`.

## Project structure

The root `uv` project manages development tools; `parallel-asset` and `parallel_training` are installed separately into
the selected Isaac Lab environment. Robot descriptions, joint contracts, profile, deploy schemas, and robot
adapters live in `src/parallel_asset/parallel_asset`; task families live in
`src/parallel_training/parallel_training/tasks`. Within a manager-based family, task-wide MDP terms live in
`mdp`, while task scenes, registrations, and agent configurations live in `config/parallel`.

## Development

Run simulator-dependent checks in the activated Isaac Lab environment. The root `uv` environment provides development
tools such as formatting and linting:

```bash
source <isaaclab-environment>/bin/activate
python -m pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
isaaclab --editor
```

The setup command selects the active interpreter and generates a git-ignored `pyrightconfig.json`. The generated
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

Ensure the activated environment includes Isaac Sim before generating the editor configuration:

```bash
isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
isaaclab --editor --isaac_path <isaac-sim-path>
```

## Isaac Sim UI extension

Add `src/parallel_training` to the Isaac Sim Extension Manager search paths, refresh, and enable the extension under
`Third Party`. Launch Isaac Sim from an environment that includes its UI dependencies. Kit loads
`parallel_training/ui_extension_example.py` through `src/parallel_training/config/extension.toml`.

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
