# MJCF ankle kinematics

The geometry source is `parallel_asset/description/mjcf/xpang_urdf_aligned.xml`, loaded through `parallel_asset.resources`.
All calculations use the knee body frame, radians, and metres. Coordinates are
`qm = [rocker_a, rocker_b]` and `qv = [ankle_pitch, ankle_roll]`, following MJCF
joint signs (not assumed world-frame Euler angles).

For chain i, A_i(qm_i) is the spherical rod joint centre on the rocker,
B_i(qv) is its equality-connect site on the foot, and L_i is the distance
from the rod ball joint to its connect site. MJCF gives L_a = 0.1783 m and
L_b = 0.1117 m. Body rotations, hinge pivots and axes are all included.

```
F_i = (||B_i - A_i||² - L_i²) / 2
F_m[i,i] = -(B_i - A_i) · dA_i/dqm_i
F_v[i,j] =  (B_i - A_i) · dB_i/dqv_j
J = -solve(F_v, F_m)
qv_dot = J @ qm_dot
tau_m = J.T @ tau_v
```

Point derivatives use rotated hinge axes crossed with the point's displacement
from the hinge pivot. No fitted sine coefficients remain. Parameters exposed by
`ankle_geometry()` are physical geometry with explicit names, e.g.
`rod_length_m`, `foot_anchor_m`, and `motor_axis`. Cached tensors are read-only.

Both sides use the same solver. Reading their geometry separately preserves the
mirror and axis conventions. In this MJCF, equal numerical motor angles produce
equal numerical pitch/roll angles on both sides, despite mirrored spatial frames.
At zero, within MJCF rounding:

```
J = [[0.5,      -0.5     ],
     [0.615385,  0.615385]]
```

This matrix is only the zero-pose value; runtime recomputes J at the current pose.

`actual_to_virtual_ankle(qm, side=..., initial_position=...)` solves the two
constraints with bounded Newton steps. Pass the previous solution to follow an
assembly branch. Motor limits are checked, virtual angles stay within MJCF limits,
and nonconvergence raises; not every pair within individual motor limits is
reachable. This is a local solver, not a global enumeration of assembly modes.

In PhysX, observations read the passive pitch/roll hinges directly, in the
declared 12-joint ordering. These are actual serial coordinates solved by the
physics loop. Motor torque conversion uses those angles and the measured motor
angles to evaluate J. The passive hinges receive no commanded torque. Numerical
constraint drift means the instantaneous map is a local tangent approximation.
Exact virtual-work equality applies before motor torque saturation and for
velocities satisfying the ideal loop constraints.

The linear solve raises at exact singularities. Near-singular poses still require
workspace/condition-number monitoring before long training or hardware use; no
damped pseudoinverse is silently substituted.

Validation:

```bash
/home/jvwei/env_isaaclab_ea/bin/python scripts/validate_ankle_geometry.py
OMNI_KIT_ACCEPT_EULA=YES \
  /home/jvwei/env_isaaclab_ea/bin/python scripts/smoke_parallel_velocity.py \
  --visualizer none --num_envs 1 --steps 3 --device cuda:0 --check_ankle
```

The CPU check compares constraint values and derivatives against MuJoCo's compiled
world-space point Jacobians at 64 poses per side. Unit tests independently check
analytic derivatives with autograd, solved FK with central differences, mirror
equivalence, batched power conjugacy and unreachable-pose rejection.
The three-step PhysX smoke checks finite values and reports rod length errors; it
does not establish long-horizon stability or validate physical hardware geometry.
