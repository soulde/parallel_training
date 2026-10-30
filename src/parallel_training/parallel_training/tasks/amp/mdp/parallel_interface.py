"""Joint and actuator interfaces for the parallel ankle articulation."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from parallel_asset.joints import (
    AMP_JOINT_NAMES,
    MOTOR_CONTROL_JOINT_NAMES,
    RSI_JOINT_NAMES,  # noqa: F401 - Re-exported for the RSL-RL runner configuration.
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _normalize_env_ids(env_ids, num_envs: int, device: torch.device) -> torch.Tensor:
    """Convert Isaac Lab's full-reset slice or explicit IDs to a device tensor."""
    if env_ids is None:
        return torch.arange(num_envs, device=device)
    if isinstance(env_ids, slice):
        return torch.arange(num_envs, device=device)[env_ids]
    return torch.as_tensor(env_ids, dtype=torch.long, device=device)


def _write_named_joint_state(asset, names, positions, velocities, env_ids, types, pos_offsets, vel_offsets, order):
    """Write the exported named joint blocks, without re-solving the closed mechanism."""
    import warp as wp

    widths = {"hinge": (1, 1), "slide": (1, 1), "ball": (4, 3)}
    names, types = tuple(names), tuple(types)
    if not names or len(set(names)) != len(names) or len(types) != len(names):
        raise ValueError("Named joint names/types must be unique and aligned")
    if any(kind not in widths for kind in types):
        raise ValueError("Unsupported named joint type for the parallel robot")
    for offsets, axis in ((pos_offsets, 0), (vel_offsets, 1)):
        if offsets is None or len(offsets) != len(names) + 1 or offsets[0] != 0:
            raise ValueError("Invalid named joint offsets")
        if any(offsets[i + 1] - offsets[i] != widths[kind][axis] for i, kind in enumerate(types)):
            raise ValueError("Named joint offsets do not match joint types")
    if positions.shape != (len(env_ids), pos_offsets[-1]) or velocities.shape != (len(env_ids), vel_offsets[-1]):
        raise ValueError("Named joint tensor dimensions do not match offsets")
    if order not in ("xyzw", "wxyz"):
        raise ValueError("Named RSI state quaternion order must be XYZW or WXYZ")
    if not torch.isfinite(positions).all() or not torch.isfinite(velocities).all():
        raise ValueError("Named joint states must be finite")
    native_positions = positions.clone()
    for i, kind in enumerate(types):
        if kind == "ball":
            start = pos_offsets[i]
            quaternion = positions[:, start:start + 4]
            if not torch.allclose(quaternion.norm(dim=-1), torch.ones_like(quaternion[:, 0]),
                                  atol=1e-4, rtol=1e-4):
                raise ValueError("Ball joint position must be a unit quaternion")
            if order == "wxyz":
                native_positions[:, start:start + 4] = quaternion[:, (1, 2, 3, 0)]
    manager, _ = _native_joint_layout(asset)
    q_starts = _native_joint_indices(asset, names, "joint_pos")[env_ids]
    v_starts = _native_joint_indices(asset, names, "joint_vel")[env_ids]
    q_indices = torch.cat([q_starts[:, i:i + 1] + torch.arange(widths[kind][0], device=asset.device)
                           for i, kind in enumerate(types)], dim=-1)
    v_indices = torch.cat([v_starts[:, i:i + 1] + torch.arange(widths[kind][1], device=asset.device)
                           for i, kind in enumerate(types)], dim=-1)
    state = manager.get_state_0()
    wp.to_torch(state.joint_q)[q_indices] = native_positions
    wp.to_torch(state.joint_qd)[v_indices] = velocities
    asset.data._reset_pose()
    asset.data._reset_velocity()


def _native_joint_layout(asset):
    """Resolve named joints to Newton's flattened q/qd offsets after model creation."""
    from isaaclab_newton.physics import NewtonManager

    model = NewtonManager.get_model()
    cached = getattr(asset, "_parallel_native_layout", None)
    if cached is None or cached[0] is not model:
        q_starts = model.joint_q_start.numpy()
        qd_starts = model.joint_qd_start.numpy()
        layout = {}
        for index, label in enumerate(model.joint_label):
            match = re.search(r"/env_(\d+)/Robot/", label)
            if match:
                name = label.rsplit("/", 1)[-1]
                layout[(int(match[1]), name)] = (int(q_starts[index]), int(qd_starts[index]))
        cached = (model, layout, {})
        asset._parallel_native_layout = cached
    return NewtonManager, cached


def _native_joint_indices(asset, names: tuple[str, ...], field: str) -> torch.Tensor:
    _, (_, layout, tensors) = _native_joint_layout(asset)
    key = (names, field)
    if key not in tensors:
        offset = 0 if field == "joint_pos" else 1
        tensors[key] = torch.tensor(
            [[layout[(env, name)][offset] for name in names] for env in range(asset.num_instances)],
            dtype=torch.long,
            device=asset.device,
        )
    return tensors[key]


def _read_newton_joint_positions(asset, names: tuple[str, ...]) -> torch.Tensor:
    import warp as wp

    manager, _ = _native_joint_layout(asset)
    return wp.to_torch(manager.get_state_0().joint_q)[_native_joint_indices(asset, names, "joint_pos")]


def _joint_tensor(asset: Articulation, names: tuple[str, ...], field: str) -> torch.Tensor:
    if field == "joint_pos":
        return _read_newton_joint_positions(asset, names)
    ids, _ = asset.find_joints(list(names), preserve_order=True, as_proxy=True)
    return getattr(asset.data, field).torch[:, ids.torch]


def set_articulation_joint_state(
    asset: Articulation,
    joint_names: tuple[str, ...],
    joint_positions: torch.Tensor,
    joint_velocities: torch.Tensor,
    env_ids: torch.Tensor,
    *,
    joint_types: tuple[str, ...],
    joint_pos_offsets: tuple[int, ...],
    joint_vel_offsets: tuple[int, ...],
    quaternion_order: str = "xyzw",
) -> None:
    """Write the named direct-motor RSI joint state to Newton's native buffers."""
    _write_named_joint_state(
        asset, joint_names, joint_positions, joint_velocities, env_ids,
        joint_types, joint_pos_offsets, joint_vel_offsets, quaternion_order,
    )


def parallel_amp_joint_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the ordered AMP joint coordinates, including passive ankle pitch/roll."""
    asset: Articulation = env.scene[asset_cfg.name]
    return _joint_tensor(asset, AMP_JOINT_NAMES, "joint_pos")


def parallel_amp_joint_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the velocity counterpart of :func:`parallel_amp_joint_pos`."""
    asset: Articulation = env.scene[asset_cfg.name]
    return _joint_tensor(asset, AMP_JOINT_NAMES, "joint_vel")


def parallel_motor_joint_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return actuated joint positions in canonical policy-control order."""
    asset: Articulation = env.scene[asset_cfg.name]
    return _joint_tensor(asset, MOTOR_CONTROL_JOINT_NAMES, "joint_pos")


def parallel_motor_joint_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return actuated joint velocities in canonical policy-control order."""
    asset: Articulation = env.scene[asset_cfg.name]
    return _joint_tensor(asset, MOTOR_CONTROL_JOINT_NAMES, "joint_vel")


@configclass
class RandomizedMotorPositionActionCfg(JointPositionActionCfg):
    """Joint position action with per-environment PD and encoder-zero randomization."""

    class_type: type[RandomizedMotorPositionAction] | str = "{DIR}.parallel_interface:RandomizedMotorPositionAction"
    per_joint_stiffness: tuple[float, ...] = ()
    per_joint_damping: tuple[float, ...] = ()
    stiffness_multiplier_range: tuple[float, float] = (0.9, 1.1)
    damping_multiplier_range: tuple[float, float] = (0.9, 1.1)
    motor_zero_offset_range: tuple[float, float] = (-0.035, 0.035)


class RandomizedMotorPositionAction(JointPositionAction):
    """Apply motor position targets with Chocolate-style reset randomization."""

    cfg: RandomizedMotorPositionActionCfg

    def __init__(self, cfg: RandomizedMotorPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._motor_zero_offsets = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        if len(cfg.per_joint_stiffness) != self.action_dim:
            raise ValueError("per_joint_stiffness must match the configured action joint order")
        if len(cfg.per_joint_damping) != self.action_dim:
            raise ValueError("per_joint_damping must match the configured action joint order")
        self._nominal_stiffness = torch.tensor(cfg.per_joint_stiffness, device=self.device)
        self._nominal_damping = torch.tensor(cfg.per_joint_damping, device=self.device)
        if os.environ.get("PARALLEL_DEBUG_PHYSICS") == "1":
            from parallel_training.scripts.physics_diagnostics import install_physics_recorder

            install_physics_recorder(self)

    def apply_actions(self) -> None:
        target = self.processed_actions + self._motor_zero_offsets
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        env_ids = _normalize_env_ids(env_ids, self.num_envs, self.device)
        count = len(env_ids)
        if hasattr(self, "_physics_reset_serial"):
            self._physics_reset_serial[env_ids] += 1
            self._physics_reset_tick[env_ids] = self._physics_tick
        kp_scale = torch.empty(count, self.action_dim, device=self.device).uniform_(
            *self.cfg.stiffness_multiplier_range
        )
        kd_scale = torch.empty(count, self.action_dim, device=self.device).uniform_(
            *self.cfg.damping_multiplier_range
        )
        self._asset.write_joint_stiffness_to_sim_index(
            stiffness=self._nominal_stiffness * kp_scale,
            joint_ids=self._joint_ids,
            env_ids=env_ids,
        )
        self._asset.write_joint_damping_to_sim_index(
            damping=self._nominal_damping * kd_scale,
            joint_ids=self._joint_ids,
            env_ids=env_ids,
        )
        self._motor_zero_offsets[env_ids] = torch.empty(count, self.action_dim, device=self.device).uniform_(
            *self.cfg.motor_zero_offset_range
        )


@configclass
