# Archived: Heading-frame motor AMP experiment

This note records an earlier experiment. Its one-off Pueue launcher has been removed; new host training uses the GA
environment at `/home/jvwei/env_isaaclab`.

There is no current heading-specific launcher; the old `pueue_direct_motor_amp_*` entry point was removed.

The historical launcher activated `~/env_isaaclab_ea`, used the pinned RSL-RL snapshot, and started a fresh
4096-environment, 30000-iteration run with seed 42. Existing checkpoints were not resumed. Each launch created a
unique run directory. Motion files were read from `data/closed_chain_tuned_amp_20261008`.

## Feature boundary

`PARALLEL_AMP_COORDINATE_FRAME=heading` enables the experiment. World-frame behavior
remains the default for historical launchers. The simulator's AMP observation and
the expert dataset's AMP feature builder call the same heading transformation.
The algorithm passes `amp_coordinate_frame` to RSL-RL's native dataset feature
builder before it precomputes transitions. No runtime method replacement is used.
The simulator imports the same public RSL-RL transformation helper. Each transition endpoint
uses its own root yaw. Root linear/angular velocity and root-relative foot positions
are rotated by inverse yaw. Joint positions and velocities are unchanged. Z remains
vertical; roll and pitch are not removed. The AMP state remains 36-dimensional.

NPZ contents, schema, quaternion conventions, and loaded raw RSI state tensors are
unchanged. RSI samples the same filtered motions as AMP, with support-height
correction applied only at reset. No separate RSI dataset directory is required.

## Current configuration

- Command ranges: forward/backward `[-0.5, 0.7]` m/s, lateral `[-0.25, 0.25]` m/s,
  yaw rate `[-0.7, 0.7]` rad/s.
- Reference motions: 12 files; exclude the five `walk_sideway` clips and A236,
  whose actual trajectory was identified as pure lateral motion.
- Physics: `dt=0.005`, one solver substep, decimation 4, implicitfast, 32 iterations.
- Nominal PD: hips/knees 40/1, ankle rocker motors 20/1; reset gain scale 0.9–1.1.
- Armature: independently scale the initial values of the 12 active motors by
  0.9–1.1 at startup. Passive joints are excluded. Newton's indexed property API
  writes the values and signals the solver model change.
- Task reward scale 0.65; style reward scale 0.14; action-rate penalty -0.0005.
- Contact friction range 0–3; existing mass and push randomization are retained.

`heading_command_ranges.json` records both measured motion percentiles and the
user-selected command limits, including source hashes. Running
`scripts/analyze_amp_command_ranges.py` refreshes measurements while preserving
the explicit user limits.

## Diagnostics and checks performed

The optional native recorder saves one finite high-speed event and continues.
Nonfinite native position or velocity stops training and saves rolling pre-step
history, post-step state, targets, and the last RSI reference.

Offline checks confirmed matching expert/simulator transformation results, unchanged
source hashes and raw RSI tensors, and global-yaw invariance to maximum absolute
error 3.6e-7. The heading-frame smoke jobs completed; the formal job was confirmed
running from iteration zero. These checks do not establish long-run stability.
