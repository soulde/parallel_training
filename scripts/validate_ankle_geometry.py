"""CPU-only independent verification against compiled MuJoCo kinematics."""

import mujoco
import numpy as np
import torch

from parallel_training.assets.ankle_mapping import (
    MJCF_PATH,
    actual_to_virtual_ankle,
    ankle_constraint_terms,
    ankle_jacobian,
)


def main():
    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(42)
    for side in ("left", "right"):
        max_error = 0.0
        for motor in rng.uniform(-0.15, 0.15, size=(64, 2)):
            qm = torch.tensor(motor, dtype=torch.float64)
            qv = actual_to_virtual_ankle(qm, side=side, tolerance=1e-13)
            joint_ids = [
                model.joint(f"{side}_ankle_{name}_joint").id for name in ("rocker_a", "rocker_b", "pitch", "roll")
            ]
            data.qpos[:] = model.qpos0
            for jid, value in zip(joint_ids, [*motor, *qv.tolist()], strict=True):
                data.qpos[model.jnt_qposadr[jid]] = value
            mujoco.mj_forward(model, data)
            derivatives, residuals = [], []
            for chain in "ab":
                rod = model.body(f"{side}_ankle_rod_{chain}_link").id
                foot_site = model.site(f"{side}_chain_{chain}_b_site").id
                rod_site = model.site(f"{side}_chain_{chain}_a_site").id
                ball_point = data.xpos[rod]
                delta = data.site_xpos[foot_site] - ball_point
                rod_length = np.linalg.norm(model.site_pos[rod_site])
                jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jp, jr, ball_point, rod)
                jf = np.zeros_like(jp)
                mujoco.mj_jacSite(model, data, jf, jr, foot_site)
                derivatives.append(delta @ (jf - jp)[:, model.jnt_dofadr[joint_ids]])
                residuals.append(0.5 * (delta @ delta - rod_length**2))
            f, fm, fv = ankle_constraint_terms(qm, qv, side)
            reference = np.asarray(derivatives)
            np.testing.assert_allclose(f.numpy(), residuals, atol=1e-12, rtol=0)
            np.testing.assert_allclose(torch.cat((fm, fv), -1).numpy(), reference, atol=1e-11, rtol=0)
            j_reference = -np.linalg.solve(reference[:, 2:], reference[:, :2])
            error = np.max(np.abs(ankle_jacobian(qm, qv, side=side).numpy() - j_reference))
            max_error = max(error, max_error)
            assert error < 1e-9
        print(f"{side}: 64 poses verified against MuJoCo, maximum Jacobian error={max_error:.3e}")


if __name__ == "__main__":
    main()
