# X-Pang Parallel MuJoCo sim2sim

This directory is a copied, standalone MuJoCo model for the parallel-ankle
robot. The visual mesh geoms use the `visual` default class and have contact
disabled. Collision uses only primitive boxes and cylinders through the
`collision` default class. The source Isaac Lab MJCF is not modified.

The policy runner follows the `amp_go2-main/sim2sim` structure. Virtual ankle
state is reconstructed from the two rocker motor encoders by the standalone
`ankle_fk.py` module; the runner does not read MuJoCo's passive ankle joint
coordinates. The same equations are available as portable C++17 files:
`ankle_fk.hpp` and `ankle_fk.cpp`.

```bash
cd /home/jvwei/parallel_training/sim2sim
uv sync
uv run python mujoco_parallel_sim2sim.py --checkpoint /absolute/path/exported/policy.pt
```

Use `--headless --steps 10` to validate a TorchScript policy without opening a
window. The runner only loads the exported actor and expects a 45-dimensional policy observation and 12 virtual
joint actions. Eight direct joint torques are applied directly; the four
virtual ankle torques are projected to the four rocker motors through the
closed-loop ankle Jacobian. A deployment program can use the C++ API as:

```cpp
auto ankle = parallel_ankle::AnkleFK::left();
auto virtual_q = ankle.solve({rocker_a_q, rocker_b_q}, previous_virtual_q);
auto virtual_dq = ankle.virtual_velocity({rocker_a_q, rocker_b_q},
                                         {rocker_a_dq, rocker_b_dq}, virtual_q);
auto motor_tau = ankle.motor_torque(motor_q, virtual_q, virtual_tau);
```

Kinematic motion playback accepts JSON files with `Frames` shaped `(N, 19)`
(`xyz + xyzw quaternion + 12 joints`) and Isaac-style NPZ files containing
`joint_pos`, `joint_names`, and `fps`:

```bash
uv run python play_parallel_motion.py /absolute/path/motions --check
uv run python play_parallel_motion.py /absolute/path/motions
```

Regenerate the copied MJCF after changing the source asset:

```bash
cd /home/jvwei/parallel_training
python3 scripts/build_sim2sim_mjcf.py
```
