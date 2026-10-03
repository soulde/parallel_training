"""Closed-chain reset-state regression tests against the checked-in MJCF."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from parallel_training.assets.ankle_mapping import (
    virtual_to_actual_ankle,
    virtual_to_actual_ankle_velocity,
)
from parallel_training.tasks.amp.mdp.parallel_interface import VIRTUAL_JOINT_NAMES

MJCF = Path(__file__).parents[1] / "src/parallel_training/assets/data/mjcf/xpang_urdf_aligned.xml"


def test_nonzero_expert_ankle_pose_produces_closed_rod_position_and_velocity_state():
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    virtual_pos = torch.tensor(
        [[0.18, -0.12, 0.08, 0.35, 0.16, -0.11, -0.14, 0.09, -0.06, 0.42, -0.13, 0.10]],
        dtype=torch.float64,
    )
    virtual_vel = torch.tensor(
        [[0.4, -0.2, 0.1, 0.6, 0.7, -0.3, -0.3, 0.25, -0.2, -0.5, -0.4, 0.2]],
        dtype=torch.float64,
    )
    motor_positions, motor_velocities = [], []
    for side, start in (("left", 4), ("right", 10)):
        ankle_pos, ankle_vel = virtual_pos[:, start : start + 2], virtual_vel[:, start : start + 2]
        motor_pos = virtual_to_actual_ankle(ankle_pos, side=side)
        motor_vel = virtual_to_actual_ankle_velocity(ankle_pos, ankle_vel, motor_pos, side=side)
        motor_positions.append(motor_pos)
        motor_velocities.append(motor_vel)

    from parallel_training.assets.mjcf_closed_chain import solve_mjcf_closed_chain_state

    rod_pos, rod_vel = solve_mjcf_closed_chain_state(
        model,
        virtual_pos,
        virtual_vel,
        torch.cat(motor_positions, dim=-1),
        torch.cat(motor_velocities, dim=-1),
    )

    assert rod_pos.shape == (1, 4, 4)
    assert rod_vel.shape == (1, 4, 3)
    np.testing.assert_allclose(np.linalg.norm(rod_pos.numpy(), axis=-1), 1.0, atol=1e-10)
    data = mujoco.MjData(model)
    qpos_addresses, dof_addresses = {}, {}
    for index in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
        qpos_addresses[name] = int(model.jnt_qposadr[index])
        dof_addresses[name] = int(model.jnt_dofadr[index])
    for column, name in enumerate(VIRTUAL_JOINT_NAMES):
        data.qpos[qpos_addresses[name]] = virtual_pos[0, column]
        data.qvel[dof_addresses[name]] = virtual_vel[0, column]
    motor_names = (
        "left_ankle_rocker_a_joint", "left_ankle_rocker_b_joint",
        "right_ankle_rocker_a_joint", "right_ankle_rocker_b_joint",
    )
    all_motor_pos = torch.cat(motor_positions, -1)
    all_motor_vel = torch.cat(motor_velocities, -1)
    for column, name in enumerate(motor_names):
        data.qpos[qpos_addresses[name]] = all_motor_pos[0, column]
        data.qvel[dof_addresses[name]] = all_motor_vel[0, column]
    for rod_index, side_chain in enumerate(("left_a", "left_b", "right_a", "right_b")):
        name = f"{side_chain.replace('_', '_ankle_rod_')}_joint"
        xyzw = rod_pos[0, rod_index].numpy()
        data.qpos[qpos_addresses[name] : qpos_addresses[name] + 4] = xyzw[[3, 0, 1, 2]]
        data.qvel[dof_addresses[name] : dof_addresses[name] + 3] = rod_vel[0, rod_index]
    mujoco.mj_forward(model, data)
    position_residuals, velocity_residuals = [], []
    for equality_index in range(model.neq):
        site1, site2 = model.eq_obj1id[equality_index], model.eq_obj2id[equality_index]
        position_residuals.append(np.linalg.norm(data.site_xpos[site1] - data.site_xpos[site2]))
        jac1 = np.zeros((3, model.nv))
        jac2 = np.zeros_like(jac1)
        rot = np.zeros_like(jac1)
        mujoco.mj_jacSite(model, data, jac1, rot, site1)
        mujoco.mj_jacSite(model, data, jac2, rot, site2)
        velocity_residuals.append(np.linalg.norm((jac1 - jac2) @ data.qvel))
    assert max(position_residuals) < 1e-6
    assert max(velocity_residuals) < 1e-6
