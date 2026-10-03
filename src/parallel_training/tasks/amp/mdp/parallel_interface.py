"""Policy-facing virtual-joint interface for the parallel ankle articulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from parallel_training.assets.ankle_mapping import (
    try_virtual_to_actual_ankle,
    try_virtual_to_actual_ankle_velocity,
    virtual_to_actual_ankle,
    virtual_to_actual_ankle_torque,
    virtual_to_actual_ankle_velocity,
)
from parallel_training.assets.newton_joint_state import (
    is_newton_asset,
    read_positions,
    reset_zero_ankle_rods,
    write_positions,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

VIRTUAL_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
DIRECT_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
)
MOTOR_JOINT_NAMES = (
    "left_ankle_rocker_a_joint",
    "left_ankle_rocker_b_joint",
    "right_ankle_rocker_a_joint",
    "right_ankle_rocker_b_joint",
)


def _joint_tensor(asset: Articulation, names: tuple[str, ...], field: str) -> torch.Tensor:
    if field == "joint_pos" and is_newton_asset(asset):
        return read_positions(asset, names)
    ids, _ = asset.find_joints(list(names), preserve_order=True, as_proxy=True)
    return getattr(asset.data, field).torch[:, ids.torch]


def set_articulation_joint_state(
    asset: Articulation,
    joint_names: tuple[str, ...],
    joint_positions: torch.Tensor,
    joint_velocities: torch.Tensor,
    env_ids: torch.Tensor,
    motor_joint_positions: torch.Tensor | None = None,
    motor_joint_velocities: torch.Tensor | None = None,
) -> None:
    """Write named joint states, synchronizing rocker motors for complete virtual ankle pairs."""
    if joint_positions.shape != joint_velocities.shape:
        raise ValueError("Joint position and velocity tensors must have identical shapes")
    if joint_positions.ndim != 2 or joint_positions.shape[1] != len(joint_names):
        raise ValueError("Joint state tensors must have shape (len(env_ids), len(joint_names))")
    if joint_positions.shape[0] != len(env_ids):
        raise ValueError("Joint state batch size must match env_ids")

    joint_ids = asset.find_joints(list(joint_names), preserve_order=True, as_proxy=True)[0].torch
    reset_rods = False
    if is_newton_asset(asset):
        ankle_names = tuple(name for name in VIRTUAL_JOINT_NAMES if "ankle" in name)
        if all(name in joint_names for name in ankle_names):
            columns = [joint_names.index(name) for name in ankle_names]
            if (joint_positions[:, columns].abs() > 1e-6).any() or (joint_velocities[:, columns].abs() > 1e-6).any():
                raise ValueError("Newton RSI currently supports only zero ankle positions and velocities")
            for cached in (motor_joint_positions, motor_joint_velocities):
                if cached is not None and (cached.abs() > 1e-6).any():
                    raise ValueError("Newton zero-ankle RSI requires zero cached motor states")
            reset_rods = True
        write_positions(asset, joint_names, joint_positions, env_ids)
    else:
        asset.write_joint_position_to_sim_index(position=joint_positions, joint_ids=joint_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_velocities, joint_ids=joint_ids, env_ids=env_ids)

    if motor_joint_positions is not None or motor_joint_velocities is not None:
        if motor_joint_positions is None or motor_joint_velocities is None:
            raise ValueError("Cached motor joint positions and velocities must be supplied together")
        expected_shape = (len(env_ids), len(MOTOR_JOINT_NAMES))
        if motor_joint_positions.shape != expected_shape or motor_joint_velocities.shape != expected_shape:
            raise ValueError(f"Cached motor joint state tensors must have shape {expected_shape}")
        motor_joint_ids = asset.find_joints(list(MOTOR_JOINT_NAMES), preserve_order=True, as_proxy=True)[0].torch
        if is_newton_asset(asset):
            write_positions(asset, MOTOR_JOINT_NAMES, motor_joint_positions, env_ids)
        else:
            asset.write_joint_position_to_sim_index(
                position=motor_joint_positions, joint_ids=motor_joint_ids, env_ids=env_ids
            )
        asset.write_joint_velocity_to_sim_index(
            velocity=motor_joint_velocities, joint_ids=motor_joint_ids, env_ids=env_ids
        )
        if reset_rods:
            reset_zero_ankle_rods(asset, env_ids)
        return

    name_to_column = {name: index for index, name in enumerate(joint_names)}
    motor_positions, motor_velocities, motor_names = [], [], []
    for side, start, motor_start in (("left", 0, 0), ("right", 6, 2)):
        ankle_names = (VIRTUAL_JOINT_NAMES[start + 4], VIRTUAL_JOINT_NAMES[start + 5])
        if not all(name in name_to_column for name in ankle_names):
            continue
        ankle_columns = [name_to_column[name] for name in ankle_names]
        virtual_position = joint_positions[:, ankle_columns]
        virtual_velocity = joint_velocities[:, ankle_columns]
        try:
            motor_position = virtual_to_actual_ankle(virtual_position, side=side)
        except (RuntimeError, ValueError) as exc:
            _, valid = try_virtual_to_actual_ankle(virtual_position, side=side)
            invalid_ids = (~valid).nonzero(as_tuple=False).flatten()[:8]
            invalid_positions = virtual_position[invalid_ids].detach().cpu().tolist()
            raise RuntimeError(
                f"{side} ankle reference IK failed for {int((~valid).sum().item())} sampled rows; "
                f"sample invalid virtual poses: {invalid_positions}"
            ) from exc
        motor_velocity = virtual_to_actual_ankle_velocity(virtual_position, virtual_velocity, motor_position, side=side)
        motor_positions.append(motor_position)
        motor_velocities.append(motor_velocity)
        motor_names.extend(MOTOR_JOINT_NAMES[motor_start : motor_start + 2])

    if motor_names:
        motor_joint_ids = asset.find_joints(motor_names, preserve_order=True, as_proxy=True)[0].torch
        if is_newton_asset(asset):
            write_positions(asset, motor_names, torch.cat(motor_positions, dim=-1), env_ids)
        else:
            asset.write_joint_position_to_sim_index(
                position=torch.cat(motor_positions, dim=-1), joint_ids=motor_joint_ids, env_ids=env_ids
            )
        asset.write_joint_velocity_to_sim_index(
            velocity=torch.cat(motor_velocities, dim=-1), joint_ids=motor_joint_ids, env_ids=env_ids
        )
    if reset_rods:
        reset_zero_ankle_rods(asset, env_ids)


def set_validate(motion_dataset) -> torch.Tensor:
    """Build and install a transition mask for reference states supported by the parallel ankles."""
    expected_names = list(VIRTUAL_JOINT_NAMES)
    if list(motion_dataset.joint_names or ()) != expected_names:
        raise ValueError("Parallel ankle validation requires the configured virtual-joint order")

    state_masks = []
    motor_positions_by_motion = []
    motor_velocities_by_motion = []
    for motion in motion_dataset.motions:
        positions = motion["joint_pos"]
        velocities = motion["joint_vel"]
        valid = torch.ones(positions.shape[0], dtype=torch.bool, device=positions.device)
        motion_motor_positions = []
        motion_motor_velocities = []
        for side, start in (("left", 4), ("right", 10)):
            ankle_position = positions[:, start : start + 2]
            ankle_velocity = velocities[:, start : start + 2]
            motor_position, position_valid = try_virtual_to_actual_ankle(ankle_position, side=side)
            motor_velocity, velocity_valid = try_virtual_to_actual_ankle_velocity(
                ankle_position, ankle_velocity, actual_position=motor_position, side=side
            )
            valid &= position_valid & velocity_valid
            motion_motor_positions.append(motor_position)
            motion_motor_velocities.append(motor_velocity)
        state_masks.append(valid)
        motor_positions_by_motion.append(torch.cat(motion_motor_positions, dim=-1))
        motor_velocities_by_motion.append(torch.cat(motion_motor_velocities, dim=-1))

    transition_mask = torch.cat([valid[:-1] & valid[1:] for valid in state_masks])
    motion_dataset.set_validate(
        transition_mask,
        reference_state_fields={
            "motor_joint_pos": motor_positions_by_motion,
            "motor_joint_vel": motor_velocities_by_motion,
        },
    )
    retained = int(transition_mask.sum().item())
    print(
        f"[AMP] Parallel ankle validation retained {retained} of {transition_mask.numel()} adjacent-frame transitions"
    )
    return transition_mask


def parallel_virtual_joint_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the 12-DOF virtual serial position contract."""
    asset: Articulation = env.scene[asset_cfg.name]
    # PhysX already solves the loop: passive serial hinges are the physical
    # virtual coordinates, without a second numerical FK solve or branch choice.
    return _joint_tensor(asset, VIRTUAL_JOINT_NAMES, "joint_pos")


def parallel_virtual_joint_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the velocity counterpart of :func:`parallel_virtual_joint_pos`."""
    asset: Articulation = env.scene[asset_cfg.name]
    return _joint_tensor(asset, VIRTUAL_JOINT_NAMES, "joint_vel")


@configclass
class ParallelVirtualJointPDActionCfg(ActionTermCfg):
    """Virtual 12-DOF position action translated to real motor torques."""

    class_type: type[ParallelVirtualJointPDAction] | str = "{DIR}.parallel_interface:ParallelVirtualJointPDAction"
    scale: float = 0.5
    kp: float = 80.0
    kd: float = 2.5
    effort_limit: float = 150.0
    kp_scale_range: tuple[float, float] = (0.9, 1.1)
    kd_scale_range: tuple[float, float] = (0.9, 1.1)
    virtual_joint_zero_offset_range: tuple[float, float] = (-0.035, 0.035)


class ParallelVirtualJointPDAction(ActionTerm):
    """PD action whose ankle torque is projected from virtual to motor coordinates."""

    cfg: ParallelVirtualJointPDActionCfg

    def __init__(self, cfg: ParallelVirtualJointPDActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._direct_ids = self._asset.find_joints(list(DIRECT_JOINT_NAMES), preserve_order=True, as_proxy=True)[0]
        self._motor_ids = self._asset.find_joints(list(MOTOR_JOINT_NAMES), preserve_order=True, as_proxy=True)[0]
        self._scale = cfg.scale
        self._raw_actions = torch.zeros(self.num_envs, 12, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        # Each virtual policy DOF receives an independent gain multiplier,
        # matching the reference AMP implementation.
        self._kp = torch.full((self.num_envs, 12), cfg.kp, device=self.device)
        self._kd = torch.full((self.num_envs, 12), cfg.kd, device=self.device)
        self._virtual_joint_zero_offset = torch.zeros(self.num_envs, 12, device=self.device)

    @property
    def action_dim(self) -> int:
        return 12

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._processed_actions = actions * self._scale

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def apply_actions(self) -> None:
        current_pos = parallel_virtual_joint_pos(self._env, SceneEntityCfg("robot"))
        current_vel = parallel_virtual_joint_vel(self._env, SceneEntityCfg("robot"))
        virtual_torque = (
            self._kp * (self._processed_actions - current_pos + self._virtual_joint_zero_offset)
            - self._kd * current_vel
        )
        direct_torque = virtual_torque[:, [0, 1, 2, 3, 6, 7, 8, 9]]
        motor_position = _joint_tensor(self._asset, MOTOR_JOINT_NAMES, "joint_pos").reshape(-1, 2, 2)
        motor_torque = torch.cat(
            [
                virtual_to_actual_ankle_torque(
                    virtual_torque[:, start : start + 2],
                    motor_position[:, leg],
                    current_pos[:, start : start + 2],
                    side=side,
                )
                for leg, start, side in ((0, 4, "left"), (1, 10, "right"))
            ],
            dim=-1,
        )
        target = torch.cat((direct_torque, motor_torque), dim=-1).clamp(-self.cfg.effort_limit, self.cfg.effort_limit)
        ids = torch.cat((self._direct_ids.torch, self._motor_ids.torch))
        self._asset.set_joint_effort_target_index(target=target, joint_ids=ids)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._raw_actions.zero_()
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            self._raw_actions[env_ids] = 0.0
        count = len(env_ids)
        self._kp[env_ids] = self.cfg.kp * torch.empty(count, 12, device=self.device).uniform_(*self.cfg.kp_scale_range)
        self._kd[env_ids] = self.cfg.kd * torch.empty(count, 12, device=self.device).uniform_(*self.cfg.kd_scale_range)
        self._virtual_joint_zero_offset[env_ids] = torch.empty(count, 12, device=self.device).uniform_(
            *self.cfg.virtual_joint_zero_offset_range
        )
