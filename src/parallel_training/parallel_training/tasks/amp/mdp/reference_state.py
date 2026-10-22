"""AMP reference-state observations and RSI reset event."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from parallel_asset.mjcf_markers import _quat_xyzw_to_matrix, load_body_sites
from parallel_asset.resources import MJCF_PATH
from rsl_rl.datasets import amp_features_to_heading_frame, amp_features_to_body_frame

from .parallel_interface import (
    parallel_amp_joint_pos,
    parallel_amp_joint_vel,
    set_articulation_joint_state,
)

_TOE_SITE_NAMES = ("left_toe", "right_toe")
_TOE_SITES = load_body_sites(MJCF_PATH, _TOE_SITE_NAMES)


def _validate_limited_rod_rsi(positions, layout):
    """Reject stale RSI data outside authored ball limits; never rewrite reference motion."""
    limits = {
        j.get("name"): float(j.get("range").split()[1])
        for j in ET.parse(MJCF_PATH).getroot().findall(".//joint[@type='ball']")
        if j.get("limited") == "true"
    }
    for i, name in enumerate(layout["joint_names"]):
        if name not in limits:
            continue
        a, b = layout["joint_pos_offsets"][i:i + 2]
        q = positions[:, a:b]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        w_index = 0 if layout["quaternion_order"] == "wxyz" else 3
        angle = 2 * torch.acos(q[:, w_index].abs().clamp(0, 1))
        if bool((angle > limits[name] + 1e-5).any()):
            raise ValueError(f"RSI data exceeds total ball rotation limit; regenerate retargeting: {name}")


def amp_observation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    key_body_names: tuple[str, ...],
    marker_site_names: tuple[str, ...] = (),
    coordinate_frame: str = "world",
) -> torch.Tensor:
    """Build the default RSL-RL AMP features used by the motion dataset."""
    asset: Articulation = env.scene[asset_cfg.name]
    keypoint_positions: list[torch.Tensor] = []
    if marker_site_names:
        missing_sites = set(marker_site_names) - _TOE_SITES.keys()
        if missing_sites:
            raise ValueError(f"Unknown AMP marker sites: {sorted(missing_sites)}")
        marker_sites = [_TOE_SITES[name] for name in marker_site_names]
        parent_names = tuple(site.body_name for site in marker_sites)
        parent_ids = asset.find_bodies(list(parent_names), preserve_order=True, as_proxy=True)[0].torch
        site_offsets = torch.tensor(
            [site.pos for site in marker_sites],
            device=asset.device,
            dtype=asset.data.body_pos_w.torch.dtype,
        )
        parent_rotation = _quat_xyzw_to_matrix(asset.data.body_quat_w.torch[:, parent_ids])
        site_offsets_w = torch.einsum("nkij,kj->nki", parent_rotation, site_offsets)
        marker_positions_rel_root_w = (
            asset.data.body_pos_w.torch[:, parent_ids]
            + site_offsets_w
            - asset.data.root_pos_w.torch[:, None, :]
        )
        keypoint_positions.append(marker_positions_rel_root_w.flatten(start_dim=1))

    if key_body_names:
        body_ids = asset.find_bodies(list(key_body_names), preserve_order=True, as_proxy=True)[0].torch
        body_offsets_w = asset.data.body_pos_w.torch[:, body_ids] - asset.data.root_pos_w.torch[:, None, :]
        keypoint_positions.append(body_offsets_w.flatten(start_dim=1))

    features = torch.cat(
        (
            # Dataset velocities are derivatives of the root link origin, not its COM.
            asset.data.root_link_lin_vel_w.torch,
            asset.data.root_ang_vel_w.torch,
            parallel_amp_joint_pos(env, asset_cfg),
            parallel_amp_joint_vel(env, asset_cfg),
            *keypoint_positions,
        ),
        dim=-1,
    )
    if coordinate_frame == "body":
        joint_dim = features.shape[-1] - 6 - sum(points.shape[-1] for points in keypoint_positions)
        return amp_features_to_body_frame(features, asset.data.root_link_quat_w.torch, joint_dim)
    if coordinate_frame == "heading":
        joint_dim = features.shape[-1] - 6 - sum(points.shape[-1] for points in keypoint_positions)
        return amp_features_to_heading_frame(features, asset.data.root_link_quat_w.torch, joint_dim)
    if coordinate_frame != "world":
        raise ValueError(f"Unknown AMP coordinate frame: {coordinate_frame}")
    return features


def reset_from_amp_reference(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    terrain_clearance: float = 0.03,
    xy_range: tuple[float, float] | None = None,
    terrain_height_sensor: str | None = None,
) -> None:
    """Consume the fixed RSI state contract; no dataset filtering or closed-chain reconstruction."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    elif isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)[env_ids]
    else:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    if env_ids.numel() == 0:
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

    reference = sampler(env_ids)
    asset: Articulation = env.scene[asset_cfg.name]
    env_origins = env.scene.env_origins[env_ids]
    root_position = reference["root_pos"].to(device=env.device, dtype=torch.float32).clone()
    if "root_height_offset" in reference:
        root_position[:, 2] += reference["root_height_offset"].to(device=env.device, dtype=torch.float32)
    # Reference XY is translation-invariant. Rough tasks randomize the spawn
    # within the assigned tile and query that exact point's terrain height.
    root_position[:, :2] = env_origins[:, :2]
    if xy_range is not None:
        root_position[:, :2] += torch.empty_like(root_position[:, :2]).uniform_(*xy_range)
    if terrain_height_sensor is None:
        root_position[:, 2] += env_origins[:, 2]
    else:
        root_position[:, 2] += _amp_reset_ground_height(env, root_position[:, :2], env_ids, terrain_height_sensor)
    root_position[:, 2] += terrain_clearance
    # Current RSL-RL RSI and Newton's root-pose writer both use XYZW.
    root_quat = reference["root_quat"].to(device=env.device, dtype=torch.float32)
    root_pose = torch.cat((root_position, root_quat), dim=-1)
    root_velocity = torch.cat(
        (reference["root_lin_vel"].to(device=env.device, dtype=torch.float32),
         reference["root_ang_vel"].to(device=env.device, dtype=torch.float32)), dim=-1
    )
    if "root_height_velocity_offset" in reference:
        root_velocity[:, 2] += reference["root_height_velocity_offset"].to(
            device=env.device, dtype=torch.float32
        )
    joint_pos = reference["joint_pos"].to(device=env.device, dtype=torch.float32)
    joint_vel = reference["joint_vel"].to(device=env.device, dtype=torch.float32)
    _validate_limited_rod_rsi(joint_pos, layout)
    env._amp_rsi_last_reference = {"joint_pos": joint_pos.detach(), "joint_vel": joint_vel.detach()}
    env._amp_rsi_last_reference_env_ids = env_ids.detach()
    if os.environ.get("PARALLEL_DEBUG_PHYSICS") == "1":
        if not hasattr(env, "_physics_rsi_reference"):
            env._physics_rsi_reference = {
                name: torch.zeros((env.num_envs, value.shape[1]), device=env.device)
                for name, value in {"root_pose": root_pose, "root_velocity": root_velocity,
                                    "joint_pos": joint_pos, "joint_vel": joint_vel}.items()
            }
        for name, value in {"root_pose": root_pose, "root_velocity": root_velocity,
                            "joint_pos": joint_pos, "joint_vel": joint_vel}.items():
            env._physics_rsi_reference[name][env_ids] = value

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


def _amp_reset_ground_height(
    env: ManagerBasedRLEnv, xy: torch.Tensor, env_ids: torch.Tensor, sensor_name: str
) -> torch.Tensor:
    """Query terrain at the new RSI spawn point instead of using stale scanner hits."""
    from isaaclab.utils.warp import raycast_mesh

    sensor = env.scene.sensors[sensor_name]
    ray_starts = torch.zeros((len(env_ids), 3), device=xy.device, dtype=xy.dtype)
    ray_starts[:, :2] = xy
    ray_starts[:, 2] = env.scene.env_origins[env_ids, 2] + 20.0
    ray_directions = torch.zeros_like(ray_starts)
    ray_directions[:, 2] = -1.0
    mesh = sensor.meshes.get((sensor.cfg.mesh_prim_paths[0], str(sensor.device)))
    if mesh is not None:
        ground_z = raycast_mesh(ray_starts, ray_directions, mesh)[0][:, 2]
    else:
        # Newton EA raycasters use the live scene BVH rather than mesh caches.
        import newton
        import warp as wp
        from isaaclab_newton.physics import NewtonManager

        worlds = torch.full((len(env_ids),), -1, dtype=torch.int32, device=xy.device)
        distance = wp.empty(len(env_ids), dtype=wp.float32, device=str(xy.device))
        newton.intersect_ray(
            NewtonManager.get_model(),
            ray_origins=wp.from_torch(ray_starts.contiguous(), dtype=wp.vec3),
            ray_directions=wp.from_torch(ray_directions.contiguous(), dtype=wp.vec3),
            ray_worlds=wp.from_torch(worlds), enable_global_world=False,
            out_dist=distance,
        )
        distance_t = wp.to_torch(distance)
        ground_z = ray_starts[:, 2] - distance_t
        ground_z = ground_z.masked_fill(distance_t < 0.0, float("nan"))
    if not torch.isfinite(ground_z).all():
        raise RuntimeError("AMP RSI terrain height query missed the ground at a sampled spawn position")
    return ground_z
