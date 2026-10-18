# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, wrap_to_pi

from .parallel_interface import AMP_JOINT_NAMES, _joint_tensor

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float,
    axis_error_scale: tuple[float, float] = (1.0, 1.0),
) -> torch.Tensor:
    """Track full body-frame velocity with configurable per-axis error scaling.

    Scaling is applied before squaring; (1, 2.8) weights lateral squared
    error by 7.84 while preserving the longitudinal reward bandwidth.
    """
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    base_velocity = quat_apply_inverse(asset.data.root_quat_w.torch, asset.data.root_link_lin_vel_w.torch)
    scale = command.new_tensor(axis_error_scale)
    error = torch.sum(torch.square((command[:, :2] - base_velocity[:, :2]) * scale), dim=1)
    return torch.exp(-error / sigma)


def track_ang_vel_z_exp(env: ManagerBasedRLEnv, command_name: str, sigma: float) -> torch.Tensor:
    """AMP yaw-rate tracking reward in the root body frame."""
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    base_angular_velocity = quat_apply_inverse(asset.data.root_quat_w.torch, asset.data.root_ang_vel_w.torch)
    error = torch.square(command[:, 2] - base_angular_velocity[:, 2])
    return torch.exp(-error / sigma)


def tracking_lin_vel_xy_rms(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Root-mean-square linear-velocity tracking error in the full body frame."""
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    base_velocity = quat_apply_inverse(asset.data.root_quat_w.torch, asset.data.root_link_lin_vel_w.torch)
    error = command[:, :2] - base_velocity[:, :2]
    return torch.sqrt(torch.mean(torch.square(error), dim=1) + 1e-8)


def tracking_ang_vel_z_rms(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Root-mean-square yaw-rate tracking error used by AMP."""
    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    base_angular_velocity = quat_apply_inverse(asset.data.root_quat_w.torch, asset.data.root_ang_vel_w.torch)
    error = command[:, 2] - base_angular_velocity[:, 2]
    return torch.sqrt(torch.square(error) + 1e-8)


def penalized_contacts(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Count penalized bodies whose recent contact force exceeds the threshold."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    peak_force = torch.linalg.vector_norm(forces, dim=-1).amax(dim=1)
    return torch.sum(peak_force > threshold, dim=1)


class ControlStepJointAccL2(ManagerTermBase):
    """Squared joint acceleration measured across policy/control steps."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._previous_joint_vel: torch.Tensor | None = None

    def reset(self, env_ids=None) -> None:
        asset = self._env.scene["robot"]
        joint_vel = _joint_tensor(asset, AMP_JOINT_NAMES, "joint_vel")
        if self._previous_joint_vel is None:
            self._previous_joint_vel = joint_vel.clone()
        else:
            indexes = slice(None) if env_ids is None else env_ids
            self._previous_joint_vel[indexes] = joint_vel[indexes]

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        joint_vel = _joint_tensor(asset, AMP_JOINT_NAMES, "joint_vel")
        if self._previous_joint_vel is None:
            self._previous_joint_vel = joint_vel.clone()
        joint_acc = (joint_vel - self._previous_joint_vel) / env.step_dt
        self._previous_joint_vel.copy_(joint_vel)
        return torch.sum(torch.square(joint_acc), dim=-1)


def pelvis_to_feet_height_below_minimum(env: ManagerBasedRLEnv, height_ratio: float = 0.35) -> torch.Tensor:
    """Terminate when pelvis-to-highest ankle-roll clearance is too small."""
    robot = env.scene["robot"]
    body_names = list(robot.body_names)
    pelvis_z = robot.data.body_pos_w.torch[:, body_names.index("pelvis"), 2]
    foot_ids = [body_names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
    highest_foot_z = robot.data.body_pos_w.torch[:, foot_ids, 2].amax(dim=-1)
    minimum_clearance = height_ratio * env.cfg.scene.robot.init_state.pos[2]
    return pelvis_z - highest_foot_z < minimum_clearance
