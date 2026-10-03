"""AMP reference-state observations and RSI reset event."""

from __future__ import annotations

from pathlib import Path

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from parallel_training.assets.mjcf_markers import load_body_sites, site_positions_in_root_frame

from .parallel_interface import (
    parallel_virtual_joint_pos,
    parallel_virtual_joint_vel,
    set_articulation_joint_state,
)

_MJCF_PATH = Path(__file__).resolve().parents[3] / "assets" / "data" / "mjcf" / "xpang_urdf_aligned.xml"
_TOE_SITE_NAMES = ("left_toe", "right_toe")
_TOE_SITES = load_body_sites(_MJCF_PATH, _TOE_SITE_NAMES)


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
    marker_site_names: tuple[str, ...] = (),
) -> torch.Tensor:
    """Build Chocolate-order AMP features, resolving marker sites from parent bodies."""
    asset: Articulation = env.scene[asset_cfg.name]
    root_quat = asset.data.root_quat_w.torch
    root_rotation = _quat_xyzw_to_matrix(root_quat)

    body_positions: list[torch.Tensor] = []
    if marker_site_names:
        missing_sites = set(marker_site_names) - _TOE_SITES.keys()
        if missing_sites:
            raise ValueError(f"Unknown AMP marker sites: {sorted(missing_sites)}")
        marker_sites = [_TOE_SITES[name] for name in marker_site_names]
        parent_names = tuple(site.body_name for site in marker_sites)
        parent_ids = asset.find_bodies(list(parent_names), preserve_order=True, as_proxy=True)[0].torch
        marker_positions_b = site_positions_in_root_frame(
            asset.data.body_pos_w.torch[:, parent_ids],
            asset.data.body_quat_w.torch[:, parent_ids],
            asset.data.root_pos_w.torch,
            root_quat,
            torch.tensor(
                [site.pos for site in marker_sites],
                device=asset.device,
                dtype=asset.data.body_pos_w.torch.dtype,
            ),
        )
        body_positions.append(marker_positions_b.flatten(start_dim=1))

    if key_body_names:
        body_ids = asset.find_bodies(list(key_body_names), preserve_order=True, as_proxy=True)[0].torch
        body_offsets_w = asset.data.body_pos_w.torch[:, body_ids] - asset.data.root_pos_w.torch[:, None, :]
        body_positions.append(torch.einsum("nij,nki->nkj", root_rotation, body_offsets_w).flatten(start_dim=1))

    return torch.cat(
        (
            parallel_virtual_joint_pos(env, asset_cfg),
            *body_positions,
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
    """Consume the fixed RSI state contract; no dataset filtering or closed-chain reconstruction."""
    if env_ids is None or len(env_ids) == 0:
        return
    sampler = getattr(env, "_amp_rsi_sampler", None)
    if sampler is None:
        if not getattr(env, "_amp_rsi_initial_reset_deferred", False):
            env._amp_rsi_initial_reset_deferred = True
            return
        raise RuntimeError("AMP RSI reset ran before the runner registered agent.sample_rsi")
    env._amp_rsi_initial_reset_deferred = True
    layout = getattr(env, "_amp_rsi_joint_layout", None)
    if layout is None:
        raise RuntimeError("AMP RSI reset requires a registered joint layout")

    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    reference = sampler(env_ids)
    asset: Articulation = env.scene[asset_cfg.name]
    env_origins = env.scene.env_origins[env_ids]
    root_position = reference["root_pos"].to(device=env.device, dtype=torch.float32) + env_origins
    # Translation-invariant AMP retains source height but starts on the assigned terrain patch.
    root_position[:, :2] = env_origins[:, :2]
    root_position[:, 2] += terrain_clearance
    root_quat = reference["root_quat"].to(device=env.device, dtype=torch.float32)
    root_pose = torch.cat((root_position, root_quat[:, [1, 2, 3, 0]]), dim=-1)
    root_velocity = torch.cat(
        (reference["root_lin_vel"].to(device=env.device, dtype=torch.float32),
         reference["root_ang_vel"].to(device=env.device, dtype=torch.float32)), dim=-1
    )
    joint_pos = reference["joint_pos"].to(device=env.device, dtype=torch.float32)
    joint_vel = reference["joint_vel"].to(device=env.device, dtype=torch.float32)
    env._amp_rsi_last_reference = {name: reference[name].detach() for name in ("joint_pos", "joint_vel")}
    env._amp_rsi_last_reference_env_ids = env_ids.detach()

    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    asset.write_root_link_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
    set_articulation_joint_state(
        asset=asset,
        joint_names=layout["joint_names"],
        joint_positions=joint_pos,
        joint_velocities=joint_vel,
        env_ids=env_ids,
        joint_types=layout["joint_types"],
        joint_pos_offsets=layout["joint_pos_offsets"],
        joint_vel_offsets=layout["joint_vel_offsets"],
        quaternion_order=layout["quaternion_order"],
    )
