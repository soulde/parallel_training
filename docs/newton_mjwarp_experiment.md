# Newton / MuJoCo Warp training baseline

Baseline branch: `fix/toe-marker-amp-nan`.

Environment: `/home/jvwei/env_isaaclab_ea`, Isaac Lab EA sources at
`/home/jvwei/IsaacLab-EA`. Newton 1.5.0 and MuJoCo Warp 3.11.0 were unchanged.
Added dependencies for the standalone MJCF importer:

- isaacsim-asset-isolated 6.1.0.0
- isaacsim-robot-schema 6.1.0.0
- usd-exchange 2.3.0
- usd-optimize 1.2.1
- usd-validation-nvidia 1.22.0
- omniverseclient 2.72.3 (required by the terrain asset resolver)

The user's PYTHONPATH prepends Isaac Sim USD 25.11, while the standalone tools
use USD 25.5. The experiment wrapper unsets PYTHONPATH only for its own process;
no global configuration or installed runtime was deleted. The probe registers
the available PhysX, MuJoCo and Newton USD schema definitions before Isaac Lab
initializes USD's schema registry. Registering PhysX metadata does not select
the PhysX solver.

## Baseline configuration

The project baseline task is `ParallelTraining-Amp-Parallel-Newton-Flat`, using
Isaac Lab EA's Newton/MJWarp backend, 5 ms physics steps, solver cap 32, and a
20 ms policy action period. Training uses the one-frame all-zero RSI dataset at
`/home/jvwei/datasets/soma_uniform/rsi_zero_pose_20261002`; expert AMP transitions
continue to come from the configured locomotion motion directory. The source
MJCF retains its closed-chain equality constraints.

## Verified scope

`scripts/pueue_probe_parallel_newton.sh --dt 0.001` (Pueue 129) and
`--dt 0.005` (Pueue 130) both exited successfully. Each uses four GPU worlds,
200 physical steps, zero gravity, no ground, no action excitation, the implicitfast
integrator and a 100-iteration MuJoCo solver cap. The generated MuJoCo model has
four equality constraints (`neq=4`). The probe bypasses the project's PhysX-only
spawner and restores a full native Newton coordinate snapshot at steps 0 and 100.
Joint positions, velocities and root positions remain finite throughout.

This is a static import/reset test, not a PPO/AMP training validation or a
dynamic closed-chain stability proof. Source MJCF collisions and inertias were
not modified. Failed earlier Pueue tasks and their logs remain intact.

## Native state handling

Newton exposes ball-joint positions as four quaternion coordinates and velocities
as three DOFs. For this robot, the joint-position array has 32 entries while the
joint-name/velocity list has 28. The generic scalar joint-position writer cannot
index the 32-entry native position array as if it were the 28-DOF velocity array.
The task uses a named native coordinate adapter for scalar joints and restores
the four rod ball quaternions/rates for all-zero RSI. Partial-environment resets
are covered by adapter tests and training smoke runs.

## Implemented zero-RSI task and training validation

The baseline task is `ParallelTraining-Amp-Parallel-Newton-Flat`. Native
position-coordinate indexing is implemented in `assets/newton_joint_state.py`;
the shared virtual interface delegates Newton position reads/writes to it.
Full zero-ankle RSI resets all four ball quaternions to xyzw identity and rates
to zero for selected environments only. Nonzero ankle positions/rates or cached
motor states are explicitly rejected; arbitrary-pose closed-chain RSI remains
unsupported. PhysX task registrations and the source MJCF remain unchanged.

The existing actor/critic/AMP layout, action mapping and reward coefficients are
retained. The position-limit reward uses the corrected native position indices.
Newton-only noise bounds are serialized as lists with numerically equivalent
per-DOF uniform noise, for compatibility with the host EA Hydra serializer.

- Task 131: dynamic 1 ms probe, four worlds, alternating 0.1 Nm motor efforts,
  400 physical steps and reset: success.
- Task 132: corresponding 5 ms probe: success.
- Task 138: 64 environments, one PPO/AMP iteration: success; model_0.pt written.
- Task 139: 4096 environments, **100 PPO/AMP iterations: success**, no reported
  NaNs. Timestep 1 ms, decimation 20 (20 ms action period), implicitfast,
  MuJoCo solver iteration cap 100, self-collision disabled, separate zero-pose
  RSI source, original expert motion source. Training time 215.28 s; wall time
  including startup 231 s. Final model_99.pt was written.
- Task 145: 64-environment smoke at **5 ms timestep, decimation 4, solver cap
  32**: success. Then 4096 environments and **100 PPO/AMP iterations** with
  the same physics settings: success in 215.22 s, no reported NaNs, final
  model_99.pt written. Action period remains 20 ms. The saved env config
  confirms `dt=0.005`, `decimation=4`, `iterations=32`, and 4096 environments.
- Task 147: default baseline config, 64 environments and one PPO/AMP iteration:
  success; saved env config confirms `dt=0.005`, `decimation=4`, and solver
  cap 32 without command-line overrides.

Task 139 output directory:
`logs/rsl_rl/parallel_amp_flat/2026-10-03_12-16-18_newton-4096x100-20261003T041615Z-2607897`.
Task 145 output directory:
`logs/rsl_rl/parallel_amp_flat/2026-10-03_12-28-20_newton-4096x100-20261003T042802Z-2618206`.
Final timeout/contact termination statistics show that the run exercised resets,
not just an uninterrupted initial rollout. These runs verify 1 ms and 5 ms
training execution through 100 iterations; they do not establish policy
convergence or sim-to-real readiness. In the 5 ms run, torso-contact
terminations were common, so its successful completion is evidence of numerical
and pipeline stability rather than a walking-quality result.

Reproduce using the persistent Pueue wrapper:

```bash
pueue add --label parallel-newton-baseline-4096x100 -- env PARALLEL_NEWTON_ENVS=4096 PARALLEL_NEWTON_ITERS=100 /home/jvwei/parallel_training/scripts/pueue_newton_smoke.sh
```

The wrapper pins rsl_rl to the same host cache revision used by Docker,
964dfcae803485cbd7f10d67e7752843ebc7ebaf. No dependency packages were removed
and no remote push was performed.
