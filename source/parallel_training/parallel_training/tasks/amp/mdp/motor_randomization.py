"""Dynamics randomization for the active motors of the Newton articulation."""

import torch

from isaaclab.managers import SceneEntityCfg

from parallel_asset.joints import MOTOR_CONTROL_JOINT_NAMES


def randomize_motor_armature(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    scale_range: tuple[float, float] = (0.9, 1.1),
) -> None:
    """Scale the initial armature independently per environment and active motor."""
    lower, upper = scale_range
    if not 0.0 < lower <= upper:
        raise ValueError("Motor armature scale must satisfy 0 < lower <= upper")
    asset = env.scene[asset_cfg.name]
    joint_ids = asset.find_joints(
        list(MOTOR_CONTROL_JOINT_NAMES), preserve_order=True, as_proxy=True
    )[0].torch
    if not hasattr(asset, "_parallel_nominal_motor_armature"):
        asset._parallel_nominal_motor_armature = asset.data.joint_armature.torch[:, joint_ids].clone()
    nominal = asset._parallel_nominal_motor_armature
    if not bool(torch.isfinite(nominal).all()) or not bool((nominal > 0.0).all()):
        raise ValueError("Active motors require finite positive nominal armature")
    if env_ids is None:
        env_ids = torch.arange(asset.num_instances, device=asset.device)
    else:
        env_ids = torch.as_tensor(env_ids, device=asset.device, dtype=torch.long)
    values = nominal[env_ids] * torch.empty_like(nominal[env_ids]).uniform_(lower, upper)
    asset.write_joint_armature_to_sim_index(
        armature=values, joint_ids=joint_ids, env_ids=env_ids
    )
