# Backward support asymmetry repair

Goal: identify and remove the fixed right-toe support bias observed in checkpoint 23500, preserving stable tracking and deployment/play agreement.

## Evidence and decision

- In 32 original-policy environments at vx=-0.3, toe-only support occupies 8.89% left / 28.76% right; all 32 favor the right foot. Median support episode: 0.14 / 0.32 s.
- Mirroring both policy observations and actions reverses the bias: 29.70% left / 7.29% right. Tracking and standing remain comparable. This isolates the fixed-side preference to the learned controller rather than a fixed physical right-leg obstruction.
- Backward reference clips do not contain the corresponding strong right-side toe preference. The previous claim of a direct knee-limit lock is contradicted by actual trajectories.
- Current training has no symmetry extension configured. An unconstrained MLP and direction-independent velocity/style objective permit a symmetry-breaking learned gait; these controls establish policy-side bias, not a particular discriminator fault.
- Symmetric inference projection f_sym(o)=0.5*(f(o)+M_action f(M_obs o)) yields 8.21% / 8.91% at vx=-0.3 and support medians 0.12 / 0.12 s. Tracking remains -0.285 m/s. Initial standing-height checks pass; full termination telemetry is being checked separately.

Use an explicit optional inference projection first, keeping raw checkpoint exports available. This does not require interrupting training or changing reference formats. Training symmetry augmentation is a separate option requiring authorization before stopping task 774.

## Implementation

1. Add a robot-specific symmetry/export helper outside rsl_rl. Resolve paired joints and scalar signs from the shared profile, with actor/action observation ordering taken from the selected deploy. Handle linear vectors as polar and angular vectors as axial under sagittal reflection.
2. Export a distinct TorchScript policy with the same 45-input/12-output contract and a companion provenance record; never overwrite the raw checkpoint or raw exported policy.
3. Add an explicit official-play flag to use the same projection. Exported JIT/ONNX under this flag must represent the projected controller, not silently export the raw actor.
4. Verify reflection involution, exact projection equivariance, scripted/eager equality, CPU inference latency, and all relative deployment paths. Run bounded tracking/support comparisons across forward/backward, lateral, turning and zero commands; count non-timeout resets.
5. If these checks pass, switch only the current play and sim2sim processes to the projected controller. Keep training 774 untouched. Save before/after metrics and rollback paths.

## Acceptance

- At vx=-0.3, aggregate left/right toe-only support difference <5 percentage points and mean per-environment absolute difference <6 percentage points, versus original approximately 19.9 points.
- Median toe support duration is comparable left/right and shorter than the original right 0.32 s.
- No material increase in non-timeout terminations or velocity/yaw tracking errors across the bounded command suite.
- Deployment TorchScript and official play implement the same transformation, with correct axial/polar vector signs and actual motor ordering.
- Do not claim that inference equivariance guarantees exact temporal gait symmetry in every trajectory, or that short simulations certify real-world safety.
