# Rod passive losses and inertia comparison

Measured on 2026-10-03 with `xpang_urdf_aligned.xml` and the Docker image based on
`nvcr.io/nvidia/isaac-lab:3.0.0-rc1`. Values below are principal inertias in kg·m².
The left and right copies have matching eigenvalues.

| Rod | Source MJCF smallest eigenvalue | Compiled MuJoCo | Converted PhysX USD | STL estimate at source mass |
| --- | ---: | ---: | ---: | ---: |
| a (14.889 g) | 1.018302e-7 | 1.000000e-6 | 1.018302e-7 | 9.841534e-8 |
| b (10.438 g) | 8.284656e-8 | 1.000000e-6 | 8.284656e-8 | 7.967161e-8 |

The STL estimate assumes homogeneous density and scales the watertight mesh's
mass properties to the MJCF mass. It supports the order of magnitude of the CAD
inertia; it does not determine the real material distribution. Mesh extents are
approximately 13.92 × 192.30 × 7.01 mm for rod a and 13.92 × 125.70 × 7.01 mm
for rod b.

The comparison above records the previous `boundinertia="1e-6"` configuration.
The user subsequently changed it to `1e-9`; recompilation now gives the raw
principal inertias for all four rods, matching the converted USD values.

MuJoCo applies the source compiler's `boundinertia="1e-6"`. The USD converter
diagonalizes the raw source tensor without applying that floor, producing
approximately 9.82× and 12.07× smaller axial inertia, respectively. The source
tensors are positive definite and consistent with the mesh estimates. No source
inertia or collision geometry was changed by the passive-loss fix.

## Passive-loss implementation

The following records the former PhysX experiment only. The project has since
selected Newton/MJWarp as its training backend; `parallel_usd.py` and its
PhysX-only USD post-processing path have been removed. Newton imports MJCF
directly, so these PhysX loss edits are not part of the current training path.

Converted spherical joints preserve `mjc:damping=0.0001` and
`mjc:frictionloss=0.001` but did not author corresponding PhysX losses.
The former `parallel_usd.py` implementation restored losses on the four
rod-to-rocker ball joints:

- Runtimes with `PhysxJointAxisAPI` use static/dynamic friction effort of
  0.001 N·m and viscous friction of 0.0001 N·m·s/rad on rotX, rotY, and rotZ.
- The current Docker runtime lacks that API. It uses zero-stiffness,
  zero-velocity-target implicit force drives for the same damping on all three
  axes, plus a separately chosen legacy friction coefficient of 0.001.
  This load-dependent, dimensionless coefficient is an approximation; it is
  not equivalent to the source's constant 0.001 N·m friction torque.
- USD angular damping is per degree/second, so the authored coefficient is
  `0.0001 * pi / 180 = 1.745329e-6`.

See NVIDIA's [PhysX joint schema](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/110.1/dev_guide/joints/physx_joint_schema.html)
and [legacy PhysxJointAPI](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_joint_a_p_i.html)
for the distinct friction units.

## Controlled tests

All comparisons use 512 environments, 24 rollout steps, and the same one-frame
zero-pose RSI source. An iteration includes PPO and AMP updates.

| Pueue task | Closed chain | Physics timestep | Passive losses | Result |
| --- | --- | --- | --- | --- |
| 111 | off | 5 ms | absent | Rod velocity reaches 3.513e9 rad/s at control step 5; NaN at step 6 |
| 112 | off | 1 ms | absent | One iteration passes |
| 114 | off | 5 ms | restored | One iteration passes; step-5 peak rod velocity about 172 rad/s |
| 115 | on | 5 ms | restored | Fails: right rod a reaches 3040 rad/s at step 4; environment 61 becomes NaN at step 5 |
| 116 | on | 1 ms | restored | One PPO/AMP iteration passes; model_0.pt written |
| 117 | on | 5 ms | restored | Reproduces step-5 NaN with closure-error instrumentation |

The timestep comparisons retain the 20 ms action period: decimation 4 at 5 ms,
and decimation 20 at 1 ms. These are smoke checks, not long-training stability
certifications.

Restoring passive losses therefore fixes the tested open-chain rollout, but is
not sufficient to stabilize the actual closed-chain configuration at 5 ms.
The remaining closed-chain failure must not be treated as a successful training
validation. The inertia floor difference is a numerical-stability candidate,
not evidence that the original CAD inertia is physically incorrect.

## Closure-error diagnosis after the compiler-floor change

Source MJCF zero-pose site discrepancies are below 9e-9 m. Task 117's actual
USD body-local joint anchors, evaluated against PhysX link poses and link-origin
velocities (EA quaternions are xyzw), have initial errors about 2–3 micrometers
and relative speeds below 9e-6 m/s. Under actions the right chain a maximum
error grows to 6.9 mm at step 1, 20 mm at step 2, and 239 mm in environment 61
at step 4, with 529 m/s relative anchor speed. NaNs follow at step 5.

Task 116 changes only the timestep/decimation/render interval, retaining the
20 ms action period, and completes one iteration at 1 ms. Its initial version
of the closure logger incorrectly interpreted xyzw as wxyz; those closure
numbers are invalid and are not used as evidence. The logger was corrected
before task 117. The training outcome and checkpoint of task 116 are valid.

These observations support a timestep-sensitive dynamic closed-loop instability,
not a large zero-pose closure mismatch or an observation concatenation bug.
They do not yet identify the precise solver/drive interaction or establish
long-training stability at 1 ms. No source inertia or collision edits were made.

## Position solver iterations set to 100

Both new tests enable the closed chain, use 512 environments, target one training
iteration, and retain the 20 ms action period. Saved env.yaml files explicitly
record position iterations 100 and velocity iterations 1.

| Pueue task | Physics timestep | Decimation | Result |
| --- | --- | --- | --- |
| 119 | 5 ms | 4 | NaN at control step 5 in environment 61; step-4 rod velocity 2.063e4 rad/s |
| 120 | 1 ms | 20 | NaN at control step 10 in environment 405 |

Neither completed the first PPO/AMP iteration. Increasing position iterations
alone is not a sufficient stability fix; even the 1 ms smoke outcome is sensitive
to the solver configuration. Further investigation should include reset-time
closure consistency: task 120 logged a second observation at control step 2 with
a 34.8 mm closure discrepancy in environment 509, after the preceding observation
at the same step had errors below 0.14 mm. This is a diagnostic lead, not a proven
cause of the later NaN in environment 405.

## Reset-state trace (task 121)

At 1 ms with 100/1 solver iterations, opt-in RSI logging reproduces the same
failure and demonstrates that rod spherical coordinates are not reset:

- Step 2 resets environment 509: rod coordinates reach 2.508 rad and velocities
  105.3 rad/s before reset; both position and velocity changes are exactly zero.
- Step 8 resets environment 193: corresponding maxima 2.810 rad and 78.26 rad/s;
  again neither rod position nor velocity changes.
- Step 10 produces NaN in environment 405, which was not among these intervening
  reset environments (all environments received the initial step-0 reset).

The shared state setter writes virtual joints and rocker motors, but not rod
spherical states. PhysX Articulation.reset only resets actuator and wrench state.
This establishes a reset-consistency defect explaining the post-reset anchor
discrepancy, but does not explain the direct dynamic failure in environment 405.
There are at least two separate diagnostic paths; resetting rods alone must not
be claimed to fix the observed NaN. No behavioral fix was applied in this audit;
only opt-in logging was added. Relevant reset/observation tests: 10 passed.
