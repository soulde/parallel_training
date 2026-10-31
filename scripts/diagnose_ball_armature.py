"""Diagnostic only: regularize passive ball inertia without changing MJCF."""
from parallel_asset.newton_runtime import initialize_newton_runtime
initialize_newton_runtime()
from newton.solvers import SolverMuJoCo
original = SolverMuJoCo._init_actuators

def regularized(self, model, spec, *args, **kwargs):
    result = original(self, model, spec, *args, **kwargs)
    values = model.joint_armature.numpy()
    starts = model.joint_qd_start.numpy()
    for index, label in enumerate(model.joint_label):
        if any(label.endswith(name) for name in ("ankle_rod_a_joint", "ankle_rod_b_joint")):
            start = int(starts[index])
            values[start:start + 3] = 0.0001
    model.joint_armature.assign(values)
    for joint in spec.joints:
        if any(joint.name.endswith(name) for name in ("ankle_rod_a_joint", "ankle_rod_b_joint")):
            joint.armature = 0.0001
    print("[Diagnostic] passive ball armature=0.0001", flush=True)
    return result
regularized._parallel_ball_limits = True
SolverMuJoCo._init_actuators = regularized
from parallel_training.scripts.train import main
main()
