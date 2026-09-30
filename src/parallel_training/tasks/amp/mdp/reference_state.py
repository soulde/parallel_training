"""AMP reference-state observations and RSI reset event."""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from .parallel_interface import VIRTUAL_JOINT_NAMES, parallel_virtual_joint_pos, parallel_virtual_joint_vel


def _quat_xyzw_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    x, y, z, w = quaternion.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def chocolate_amp_observation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    key_body_names: tuple[str, ...],
) -> torch.Tensor:
    """Build Chocolate-order AMP features for the parallel robot (42 values)."""
    asset: Articulation = env.scene[asset_cfg.name]
    body_ids = asset.find_bodies(list(key_body_names), preserve_order=True, as_proxy=True)[0].torch
    root_quat = asset.data.root_quat_w.torch
    root_rotation = _quat_xyzw_to_matrix(root_quat)
    body_offsets_w = asset.data.body_pos_w.torch[:, body_ids] - asset.data.root_pos_w.torch[:, None, :]
    body_positions_b = torch.einsum("nij,nki->nkj", root_rotation, body_offsets_w).flatten(start_dim=1)
    return torch.cat(
        (
            parallel_virtual_joint_pos(env, asset_cfg),
            body_positions_b,
            asset.data.root_link_lin_vel_b.torch,
            asset.data.root_link_ang_vel_b.torch,
            parallel_virtual_joint_vel(env, asset_cfg),
        ),
        dim=-1,
    )


def reset_from_amp_reference(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    terrain_clearance: float = 0.03,
) -> None:
    """Reset selected environments from a reference frame sampled by the AMP agent."""
    if env_ids is None or len(env_ids) == 0:
        return
    sampler = getattr(env, "_amp_rsi_sampler", None)
    if sampler is None:
        if not getattr(env, "_amp_rsi_initial_reset_deferred", False):
            env._amp_rsi_initial_reset_deferred = True
            return
        raise RuntimeError("AMP RSI reset ran before the runner registered agent.sample_rsi")
    env._amp_rsi_initial_reset_deferred = True

    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    reference = sampler(env_ids)
    asset: Articulation = env.scene[asset_cfg.name]
    env_origins = env.scene.env_origins[env_ids]
    reference_root_position = reference["root_pos"].to(device=env.device, dtype=torch.float32)
    root_position = reference_root_position + env_origins
    # Keep RSI on the terrain generator's designated spawn patch. Reference
    # clip XY is irrelevant to the translation-invariant AMP features, and
    # carrying it over could place the robot on a different-height rough cell.
    root_position[:, :2] = env_origins[:, :2]
    root_position[:, 2] += terrain_clearance
    root_pose = torch.cat(
        (root_position, reference["root_quat_xyzw"].to(device=env.device, dtype=torch.float32)), dim=-1
    )
    root_velocity = torch.cat(
        (
            reference["root_lin_vel"].to(device=env.device, dtype=torch.float32),
            reference["root_ang_vel"].to(device=env.device, dtype=torch.float32),
        ),
        dim=-1,
    )
    joint_ids = asset.find_joints(list(VIRTUAL_JOINT_NAMES), preserve_order=True, as_proxy=True)[0].torch

    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    asset.write_root_link_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
    asset.write_joint_position_to_sim_index(
        position=reference["joint_pos"].to(device=env.device, dtype=torch.float32),
        joint_ids=joint_ids,
        env_ids=env_ids,
    )
    asset.write_joint_velocity_to_sim_index(
        velocity=reference["joint_vel"].to(device=env.device, dtype=torch.float32),
        joint_ids=joint_ids,
        env_ids=env_ids,
    )
