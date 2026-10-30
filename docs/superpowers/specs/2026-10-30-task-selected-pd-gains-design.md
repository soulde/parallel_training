# Task-Selected PD Gain Configuration

## Intent

Keep position-servo gain selection in the task-selected deploy contract. The deploy points to that robot asset's single profile; Isaac Lab and `robot_deploy_real` derive identical Kp/Kd from its identified output-side inertia. The shared asset package must not select a particular deploy or profile at import time.

## Scope

- Remove the default deploy path and deploy-file reads from shared asset module initialization.
- Use each motor task's `deployment_config` to select a deploy; load the single profile referenced by that deploy.
- Add an explicit `natural_frequency_damping_ratio` gain method while preserving an `explicit` Kp/Kd method for existing deploys.
- Move motor-type-to-joint mapping into the selected deploy.
- Use `profile.joints[<joint>].actuator.armature` as identified output-side equivalent inertia J. Do not multiply by gear ratio again.
- Apply the resolved per-joint gains to both Isaac Lab articulation actuators and randomized motor-position actions.
- Make C++ runtime resolve the selected deploy's gains from the same profile and formula. Keep optional Kp/Kd arrays only as derived compatibility snapshots.

## Contract and calculation

For each joint, the deploy selects a motor type and supplies `natural_frequency_hz` and `damping_ratio` for that motor. For the corresponding profile inertia:

```text
omega_n = 2 * pi * natural_frequency_hz
Kp = J * omega_n^2
Kd = 2 * damping_ratio * J * omega_n
```

The natural-frequency method reads the frequency, damping ratio, joint-to-motor mapping, and profile inertia needed by the formula. Optional serialized `stiffness`/`damping` vectors are outputs for older consumers, never the source of truth. Runtime training and inference do not perform deploy conformance checks; a dedicated deploy checker owns those checks, while runtime parsing/configuration errors propagate normally. The explicit method continues to use those vectors directly.

## Runtime ownership

- Each robot asset owns one profile and its model; pure gain-resolution helpers accept a deploy and profile as arguments, with no implicit default deploy/profile selection.
- An Isaac Lab task owns `deployment_config` and resolves gains during task configuration. The task selects the contract; asset helpers only apply the resolved values to its generic zero-gain articulation configuration.
- `robot_deploy_real` continues selecting a deploy through its runtime YAML. Its C++ policy loader uses that selected contract and the same profile to derive the command gains.

## Approaches

1. Keep the current fixed Kp/Kd arrays in the deploy and have Isaac Lab read them. This is the smallest change, but frequency or inertia edits can leave the deploy arrays stale.
2. Store natural-frequency settings and joint-to-motor mapping in each selected deploy; derive gains in both Python and C++, with optional arrays retained as compatibility snapshots. **Chosen:** this makes the selected deploy the single source of truth across training and hardware inference.
3. Keep one canonical deploy hardcoded by the asset package. Rejected because a shared asset must support multiple tasks and deploy profiles.

## Not in scope

- Re-estimating motor inertias or natural frequencies.
- Changing the current A10020/A8112/A4310 tuning values, effort limits, action scale, or actuator randomization ranges.
- Changing non-motor virtual-joint PD behavior unless that task explicitly consumes a deploy contract for its servo gains.
- Hardware CAN/IMU configuration.

## Acceptance criteria

- Two task configs can select different deploy contracts and receive their own resolved per-joint Kp/Kd without changing asset imports.
- The selected deploy's natural-frequency method produces the documented formula values from the selected robot profile.
- Isaac Lab articulation and action use the same resolved vectors.
- C++ `rdeploy` emits the same gains for the same deploy/profile pair; unsupported gain methods surface as configuration errors.
- Existing explicit-gain deployment contracts remain loadable.
