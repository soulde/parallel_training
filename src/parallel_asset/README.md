# Parallel Robot Assets

Installable asset package for the parallel-ankle robot. It owns the URDF and closed-chain MJCF descriptions, meshes,
canonical joint contracts, the version 2 robot profile, deployment schemas, and robot-specific simulator adapters.
The base install contains only Python resource helpers and asset files; it does not install Torch or Isaac Lab. Load
files through `parallel_asset.resources.get_asset_path()` so editable and wheel installations use the same paths.

Optional extras add heavier APIs: `contracts` for JSON Schema validation, `geometry` for Torch/MuJoCo kinematics, and
`isaaclab` for Isaac Lab robot configuration.

The serial URDF and closed-chain MJCF are distinct model interfaces. See
[`description/ASSET_PROVENANCE.md`](parallel_asset/description/ASSET_PROVENANCE.md) for model roles and unresolved
source/license details. Validate the canonical model contract with `parallel_asset.profile.load_profile()` and the
motor AMP deployment contract with `parallel_asset.deploy.load_deploy("deploy/amp_motor_flat/deploy.json")`.

## Parallel V2

Load the full-body model via `parallel_asset.PARALLEL_V2_MJCF_PATH`.
The MJCF includes the updated motor limits and resolves its meshes relative
to the model file.

From the repository root, run the suspension demo with MuJoCo:

```bash
uv run --no-project --with mujoco python scripts/mujoco_suspend.py
uv run --no-project --with mujoco python scripts/mujoco_suspend.py --headless
```

### SOMA closed-chain retargeting

Install this package into the same Python environment as
`soma-retargeter[closed-chain]`. SOMA discovers the `parallel_v2` target
through the installed entry point. Select source `soma` and target
`parallel_v2` in the converter. The V2 MJCF and mapping are bundled
in this package. The CSV profile exports the 27 independent motor joints
in MJCF actuator order. Passive joint coordinates are reconstructed for
playback by solving the waist and ankle loop closures.
