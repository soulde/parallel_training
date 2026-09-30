"""Policy-facing virtual-joint interface for the parallel ankle articulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from parallel_training.assets.ankle_mapping import (
    virtual_to_actual_ankle_torque,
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
    ids, _ = asset.find_joints(list(names), preserve_order=True, as_proxy=True)
    return getattr(asset.data, field).torch[:, ids.torch]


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
        virtual_torque = self._kp * (
            self._processed_actions - current_pos + self._virtual_joint_zero_offset
        ) - self._kd * current_vel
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
        self._virtual_joint_zero_offset[env_ids] = torch.empty(
            count, 12, device=self.device
        ).uniform_(*self.cfg.virtual_joint_zero_offset_range)
