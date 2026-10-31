"""Dynamics randomization for the active motors of the Newton articulation."""

import torch
import math
import re
import xml.etree.ElementTree as ET

from isaaclab.managers import SceneEntityCfg

from parallel_asset.joints import MOTOR_CONTROL_JOINT_NAMES
from parallel_asset.resources import MJCF_PATH


def _normalize_env_ids(env_ids, num_envs: int, device: torch.device) -> torch.Tensor:
    """Accept explicit IDs, all environments, or Isaac Lab's full-reset slice."""
    if env_ids is None:
        return torch.arange(num_envs, device=device)
    if isinstance(env_ids, slice):
        return torch.arange(num_envs, device=device)[env_ids]
    return torch.as_tensor(env_ids, device=device, dtype=torch.long)


def restore_ball_joint_friction_from_mjcf(env, env_ids, asset_cfg: SceneEntityCfg) -> None:
    """Restore authored ball-joint dry friction lost by the Newton USD importer.

    Use the articulation property API so user buffers, native model and solver
    notifications stay consistent. Each ball's three scalar DOFs receive its
    MJCF frictionloss value (N m); motor and other passive joints are untouched.
    """
    asset = env.scene[asset_cfg.name]
    coefficients = {
        joint.attrib["name"]: float(joint.attrib.get("frictionloss", "0"))
        for joint in ET.parse(MJCF_PATH).getroot().iter("joint")
        if joint.attrib.get("type") == "ball" and "name" in joint.attrib
    }
    if not coefficients or any(not math.isfinite(value) or value < 0 for value in coefficients.values()):
        raise ValueError("MJCF ball joints must have finite nonnegative frictionloss")
    patterns = [re.escape(name) + r":[0-2]" for name in coefficients]
    joint_ids, names = asset.find_joints(patterns, preserve_order=True, as_proxy=True)
    if len(names) != 3 * len(coefficients):
        raise ValueError("Expected exactly three articulation DOFs per MJCF ball joint")
    env_ids = _normalize_env_ids(env_ids, asset.num_instances, asset.device)
    values = torch.tensor(
        [coefficients[name.rsplit(":", 1)[0]] for name in names], device=asset.device, dtype=torch.float32
    ).expand(len(env_ids), -1).contiguous()
    asset.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=values, joint_ids=joint_ids.torch, env_ids=env_ids
    )
    print(f"[Ball friction] Restored MJCF frictionloss on {len(names)} DOFs: {coefficients}", flush=True)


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
    env_ids = _normalize_env_ids(env_ids, asset.num_instances, asset.device)
    values = nominal[env_ids] * torch.empty_like(nominal[env_ids]).uniform_(lower, upper)
    asset.write_joint_armature_to_sim_index(
        armature=values, joint_ids=joint_ids, env_ids=env_ids
    )


def randomize_ball_armature(env, env_ids, asset_cfg: SceneEntityCfg,
                           scale_range: tuple[float, float] = (0.8, 1.2)) -> None:
    """Scale each ball's authored armature with one shared factor for its three axes."""
    asset = env.scene[asset_cfg.name]
    authored = {j.attrib["name"]: float(j.attrib.get("armature", "0"))
                for j in ET.parse(MJCF_PATH).getroot().iter("joint")
                if j.attrib.get("type") == "ball"}
    names = list(authored)
    ids, resolved = asset.find_joints(
        [re.escape(name) + r":[0-2]" for name in names], preserve_order=True, as_proxy=True
    )
    env_ids = _normalize_env_ids(env_ids, asset.num_instances, asset.device)
    scales = torch.empty((len(env_ids), len(names)), device=asset.device).uniform_(*scale_range)
    values = torch.stack([scales[:, names.index(name.rsplit(":", 1)[0])]
                          * authored[name.rsplit(":", 1)[0]] for name in resolved], dim=-1)
    asset.write_joint_armature_to_sim_index(armature=values, joint_ids=ids.torch, env_ids=env_ids)
    print(f"[Ball armature] nominal={authored}, scale={scale_range}", flush=True)
