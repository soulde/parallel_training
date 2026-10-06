"""Solve passive rod ball-joint states for expert poses from the project MJCF."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from parallel_training.tasks.amp.mdp.parallel_interface import AMP_JOINT_NAMES, MOTOR_JOINT_NAMES

ROD_JOINT_NAMES = tuple(
    f"{side}_ankle_rod_{chain}_joint" for side in ("left", "right") for chain in "ab"
)
ROD_EQUALITY_NAMES = tuple(
    f"{side}_chain_{chain}" for side in ("left", "right") for chain in "ab"
)
_POSITION_TOLERANCE_M = 1.0e-6
_VELOCITY_TOLERANCE_MPS = 1.0e-6


def solve_mjcf_closed_chain_state(
    model: mujoco.MjModel,
    amp_joint_position: torch.Tensor,
    amp_joint_velocity: torch.Tensor,
    motor_position: torch.Tensor,
    motor_velocity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return four rod ball states as Newton XYZW quaternions and angular rates."""
    if amp_joint_position.ndim != 2 or amp_joint_position.shape[1] != len(AMP_JOINT_NAMES):
        raise ValueError("amp_joint_position must have shape (batch, 12)")
    if amp_joint_velocity.shape != amp_joint_position.shape:
        raise ValueError("amp_joint_velocity must match amp_joint_position")
    batch = amp_joint_position.shape[0]
    expected_motor_shape = (batch, len(MOTOR_JOINT_NAMES))
    if motor_position.shape != expected_motor_shape or motor_velocity.shape != expected_motor_shape:
        raise ValueError(f"motor state tensors must have shape {expected_motor_shape}")

    def joint_id(name: str) -> int:
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if index < 0:
            raise ValueError(f"MJCF is missing joint {name!r}")
        return index

    scalar_names = (*AMP_JOINT_NAMES, *MOTOR_JOINT_NAMES)
    scalar_ids = [joint_id(name) for name in scalar_names]
    rod_ids = [joint_id(name) for name in ROD_JOINT_NAMES]
    rod_qadr = [int(model.jnt_qposadr[index]) for index in rod_ids]
    rod_dadr = [int(model.jnt_dofadr[index]) for index in rod_ids]
    equalities = []
    for name in ROD_EQUALITY_NAMES:
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
        if eq_id < 0:
            raise ValueError(f"MJCF is missing closure equality {name!r}")
        equalities.append((int(model.eq_obj1id[eq_id]), int(model.eq_obj2id[eq_id])))

    source_device, source_dtype = amp_joint_position.device, amp_joint_position.dtype
    vp = amp_joint_position.detach().to(device="cpu", dtype=torch.float64).numpy()
    vv = amp_joint_velocity.detach().to(device="cpu", dtype=torch.float64).numpy()
    mp = motor_position.detach().to(device="cpu", dtype=torch.float64).numpy()
    mv = motor_velocity.detach().to(device="cpu", dtype=torch.float64).numpy()
    qadr = [int(model.jnt_qposadr[index]) for index in scalar_ids]
    dadr = [int(model.jnt_dofadr[index]) for index in scalar_ids]
    data = mujoco.MjData(model)
    rod_quaternions = np.empty((batch, 4, 4), dtype=np.float64)
    rod_rates = np.empty((batch, 4, 3), dtype=np.float64)

    def close_position() -> bool:
        for _ in range(40):
            mujoco.mj_forward(model, data)
            residuals = np.stack([data.site_xpos[a] - data.site_xpos[b] for a, b in equalities])
            if np.max(np.linalg.norm(residuals, axis=-1)) < _POSITION_TOLERANCE_M:
                return True
            delta = np.zeros(model.nv, dtype=np.float64)
            for chain, (site1, _) in enumerate(equalities):
                jac_pos = np.zeros((3, model.nv), dtype=np.float64)
                jac_rot = np.zeros_like(jac_pos)
                mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site1)
                dofs = slice(rod_dadr[chain], rod_dadr[chain] + 3)
                step, _, rank, _ = np.linalg.lstsq(jac_pos[:, dofs], -residuals[chain], rcond=None)
                if rank < 2 or not np.isfinite(step).all():
                    return False
                delta[dofs] = step
            mujoco.mj_integratePos(model, data.qpos, delta, 1.0)
        mujoco.mj_forward(model, data)
        residuals = np.stack([data.site_xpos[a] - data.site_xpos[b] for a, b in equalities])
        return np.max(np.linalg.norm(residuals, axis=-1)) < _POSITION_TOLERANCE_M

    for row in range(batch):
        data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        data.qpos[qadr] = np.concatenate((vp[row], mp[row]))
        data.qvel[dadr] = np.concatenate((vv[row], mv[row]))

        if not close_position():
            target_position = data.qpos[qadr].copy()
            data.qpos[:] = model.qpos0
            for fraction in (0.25, 0.5, 0.75, 1.0):
                data.qpos[qadr] = target_position * fraction
                if not close_position():
                    break
        if np.max(
            np.linalg.norm(
                np.stack([data.site_xpos[a] - data.site_xpos[b] for a, b in equalities]), axis=-1
            )
        ) >= _POSITION_TOLERANCE_M:
            raise RuntimeError("Rod closure position solve did not converge")

        mujoco.mj_forward(model, data)
        for chain, (site1, site2) in enumerate(equalities):
            jac1 = np.zeros((3, model.nv), dtype=np.float64)
            rot1 = np.zeros_like(jac1)
            jac2 = np.zeros_like(jac1)
            rot2 = np.zeros_like(jac1)
            mujoco.mj_jacSite(model, data, jac1, rot1, site1)
            mujoco.mj_jacSite(model, data, jac2, rot2, site2)
            dofs = slice(rod_dadr[chain], rod_dadr[chain] + 3)
            other_rate = data.qvel.copy()
            other_rate[dofs] = 0.0
            rhs = -(jac1 - jac2) @ other_rate
            rod_rate, _, rank, _ = np.linalg.lstsq(jac1[:, dofs], rhs, rcond=None)
            if rank < 2 or not np.isfinite(rod_rate).all():
                raise RuntimeError(f"Rod closure velocity solve is singular for {ROD_JOINT_NAMES[chain]}")
            data.qvel[dofs] = rod_rate
            quat_wxyz = data.qpos[rod_qadr[chain] : rod_qadr[chain] + 4]
            rod_quaternions[row, chain] = quat_wxyz[[1, 2, 3, 0]]
            rod_rates[row, chain] = rod_rate

        mujoco.mj_forward(model, data)
        for (site1, site2), name in zip(equalities, ROD_JOINT_NAMES, strict=True):
            jac1 = np.zeros((3, model.nv), dtype=np.float64)
            rot1 = np.zeros_like(jac1)
            jac2 = np.zeros_like(jac1)
            rot2 = np.zeros_like(jac2)
            mujoco.mj_jacSite(model, data, jac1, rot1, site1)
            mujoco.mj_jacSite(model, data, jac2, rot2, site2)
            if np.linalg.norm(data.site_xpos[site1] - data.site_xpos[site2]) >= _POSITION_TOLERANCE_M:
                raise RuntimeError(f"Rod closure position residual exceeds tolerance for {name}")
            if np.linalg.norm((jac1 - jac2) @ data.qvel) >= _VELOCITY_TOLERANCE_MPS:
                raise RuntimeError(f"Rod closure velocity residual exceeds tolerance for {name}")

    return (
        torch.as_tensor(rod_quaternions, device=source_device, dtype=source_dtype),
        torch.as_tensor(rod_rates, device=source_device, dtype=source_dtype),
    )
