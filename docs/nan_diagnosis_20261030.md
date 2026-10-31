# 2026-10-30 AMP NaN diagnosis

## Finding

The reproduced failure is a numerical instability of the passive ankle rod / closed-chain dynamics at the current 5 ms timestep. Four rod ball joints have zero armature and an axial effective inertia near 1e-7 kg m². Their rotational velocities grow abruptly, the closure and joint-limit errors grow, and nonfinite states follow. Adding 1e-4 kg m² armature to each ball joint's three velocity DOFs suppresses this failure in the controlled 1000-iteration run.

This identifies the demonstrated instability and a verified regularization. It does not establish a particular upstream software bug, prove that CAD inertias are physically wrong, or certify 100000-iteration stability. The large matrix condition number supports numerical sensitivity; it alone does not prove a floating-point failure. CPU MuJoCo can automatically reset unstable states, so finite CPU output alone is not a stability test.

## Controlled evidence

Baseline Pueue 767 output:
`logs/rsl_rl/parallel_amp_motor_flat/2026-10-30_22-12-25_amp-flat-constraint-diagnostic-20261030T141222Z-682433`

Regularized Pueue 769 output:
`logs/rsl_rl/parallel_amp_motor_flat/2026-10-30_22-23-11_amp-flat-ball-armature1e4-validation1000-20261030T142308Z-688872`

Both use 4096 environments, seed 42, plane terrain, dt=0.005, decimation=4, implicitfast, Newton solver with 32 iterations, self-collision disabled, the same 19 motions, the same deploy gains and randomization.

Saved env.yaml differs only in log_dir. Array comparisons of physics_initial_parameters.npz confirm identical randomized body masses, body inertias, joint damping/friction/effort limits, and equality data/solref/solimp. The deliberate difference is ball armature: 0 to 0.0001 on left/right ankle rod a/b, three axes each. The diagnostic wrapper modifies both the native buffers and the compiled MuJoCo specification before compilation; the authored MJCF is unchanged.

- Baseline 767: nonfinite at physics tick 1345 in environment 781, after iteration 55; recorded in physics_first_unstable_1793369644665353957.npz.
- Regularization smoke 768: 100 iterations completed.
- Regularization validation 769: all 1000 iterations completed in 1320.43 s training time; model_999.pt written, no high-speed (>200 native velocity units/s) or nonfinite diagnostic snapshots.
- Final validation metrics: timeout termination 0.9752, torso-contact termination 0.0248; XY velocity error 0.1052, yaw velocity error 0.2644. These are training metrics, not an independent deployment evaluation.

The smallest mass-matrix mode in replay is concentrated on rod ball rotation. Representative unregularized condition number is approximately 2.1e8, minimum eigenvalue 9.4e-8 to 9.8e-8; adding ball armature lowers the condition number to approximately 2.0e5 and raises the minimum eigenvalue to approximately 1.0e-4.

## Other controls

- 753: self-collision off, failure after iteration 43.
- 754: old PD 80/2.5, failure after iteration 62.
- 758: old model and old PD, failure after iteration 72.
- 757: all contacts disabled, no contact records, still nonfinite.
- 761: all ball limits disabled, four closed chains retained, still nonfinite.
- 765: suppress reset-time stiffness/damping writes, still nonfinite.
- 766: CUDA Graph disabled, still nonfinite.
- 759: fixed random action sequence without learning, 2500 control steps passed. The failure depends on the reached motion/state trajectory.

Actual solver motor force limits are 150/90/36 N m as configured. Ball limits are 45 degrees and passive losses reach the solver. Quaternion finite differences confirm the reference ball rates are in the parent anchor frame, matching Newton; native/MuJoCo state conversion checks do not show a pre-failure mismatch.

## Reproduction and application scope

Diagnostic entry point: `scripts/diagnose_ball_armature.py`.
Persistent 1000-iteration wrapper: `scripts/pueue_amp_flat_ball_armature_validation.sh`.
Snapshot replay: `scripts/replay_physics_snapshot_cpu.py`.

Current runtime: Newton 1.6.1, MuJoCo 3.12.0, MuJoCo Warp 3.12.0, Warp 1.17.0.

## Production application (2026-10-31)

After the user approved the fix, the single shared MJCF was updated with passive ball armature 0.0001. The Newton compatibility adapter also restores this authored value, because its current spherical-joint USD importer reads damping but omits armature. Startup randomization scales motor and ball armatures by 0.8–1.2; each ball uses one shared multiplier on all three axes. CAD inertia tensors and identified motor-profile values are unchanged.

Pueue 771 passed a 4096-environment, 100-iteration smoke with these production settings, then started a fresh 100000-iteration plane run. Solver snapshots confirm ball armatures in approximately 8e-5–1.2e-4, ball limits enabled, contacts enabled, self-collision disabled, 32 solver iterations, and njmax restored to 1000. Production training uses the standard entry point rather than diagnostic monkeypatch scripts. Deployment behavior still requires its own evaluation; the running job is not evidence that all 100000 iterations have completed.
