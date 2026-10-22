"""Joint and actuator interfaces for the parallel ankle articulation."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

import mujoco
import torch

from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ActionTerm, ActionTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from parallel_asset.ankle_mapping import (
    MJCF_PATH,
    try_virtual_to_actual_ankle,
    try_virtual_to_actual_ankle_velocity,
    virtual_to_actual_ankle,
    virtual_to_actual_ankle_torque,
    virtual_to_actual_ankle_velocity,
)
from parallel_asset.joints import (
    AMP_JOINT_NAMES,
    DIRECT_JOINT_NAMES,
    MOTOR_CONTROL_JOINT_NAMES,
    MOTOR_JOINT_NAMES,
    RSI_JOINT_NAMES,  # noqa: F401 - Re-exported for the RSL-RL runner configuration.
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# Compatibility alias for existing datasets, configs, and the retained baseline action.
VIRTUAL_JOINT_NAMES = AMP_JOINT_NAMES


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


def _write_newton_joint_positions(
    asset, names: tuple[str, ...], positions: torch.Tensor, env_ids: torch.Tensor
) -> None:
    import warp as wp

    manager, _ = _native_joint_layout(asset)
    indices = _native_joint_indices(asset, names, "joint_pos")
    wp.to_torch(manager.get_state_0().joint_q)[indices[env_ids]] = positions
    asset.data._reset_pose()


def _reset_zero_ankle_rods(asset, env_ids: torch.Tensor) -> None:
    """Reset the four native ball-joint quaternions/rates for the zero-ankle baseline."""
    import warp as wp

    names = tuple(f"{side}_ankle_rod_{chain}_joint" for side in ("left", "right") for chain in "ab")
    manager, _ = _native_joint_layout(asset)
    q_indices = _native_joint_indices(asset, names, "joint_pos")[env_ids]
    qd_indices = _native_joint_indices(asset, names, "joint_vel")[env_ids]
    state = manager.get_state_0()
    q = wp.to_torch(state.joint_q)
    qd = wp.to_torch(state.joint_qd)
    q[q_indices[..., None] + torch.arange(4, device=asset.device)] = torch.tensor(
        [0.0, 0.0, 0.0, 1.0], device=asset.device, dtype=q.dtype
    )
    qd[qd_indices[..., None] + torch.arange(3, device=asset.device)] = 0.0
    asset.data._reset_pose()
    asset.data._reset_velocity()


def _write_newton_rod_states(
    asset, positions: torch.Tensor, velocities: torch.Tensor, env_ids: torch.Tensor
) -> None:
    """Write four Newton ball-joint XYZW quaternions and angular rates."""
    import warp as wp

    expected_pos = (len(env_ids), 4, 4)
    expected_vel = (len(env_ids), 4, 3)
    if positions.shape != expected_pos or velocities.shape != expected_vel:
        raise ValueError(f"Rod state tensors must have shapes {expected_pos} and {expected_vel}")
    if not torch.isfinite(positions).all() or not torch.isfinite(velocities).all():
        raise ValueError("Rod state tensors must be finite")
    quat_norm = positions.norm(dim=-1)
    if not torch.allclose(quat_norm, torch.ones_like(quat_norm), atol=1e-4, rtol=1e-4):
        raise ValueError("Rod joint positions must be unit XYZW quaternions")

    names = tuple(f"{side}_ankle_rod_{chain}_joint" for side in ("left", "right") for chain in "ab")
    manager, _ = _native_joint_layout(asset)
    q_indices = _native_joint_indices(asset, names, "joint_pos")[env_ids]
    qd_indices = _native_joint_indices(asset, names, "joint_vel")[env_ids]
    state = manager.get_state_0()
    q = wp.to_torch(state.joint_q)
    qd = wp.to_torch(state.joint_qd)
    components = torch.arange(4, device=asset.device)
    rates = torch.arange(3, device=asset.device)
    q[q_indices[..., None] + components] = positions
    qd[qd_indices[..., None] + rates] = velocities
    asset.data._reset_pose()
    asset.data._reset_velocity()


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
    motor_joint_positions: torch.Tensor | None = None,
    motor_joint_velocities: torch.Tensor | None = None,
    rod_joint_positions: torch.Tensor | None = None,
    rod_joint_velocities: torch.Tensor | None = None,
    *,
    joint_types: tuple[str, ...] | None = None,
    joint_pos_offsets: tuple[int, ...] | None = None,
    joint_vel_offsets: tuple[int, ...] | None = None,
    quaternion_order: str = "xyzw",
) -> None:
    """Write named joint states, synchronizing rocker motors for complete passive ankle pairs."""
    if joint_types is not None:
        if any(value is not None for value in (motor_joint_positions, motor_joint_velocities,
                                               rod_joint_positions, rod_joint_velocities)):
            raise ValueError("Named RSI state cannot be mixed with legacy motor/rod fields")
        _write_named_joint_state(asset, joint_names, joint_positions, joint_velocities, env_ids,
                                 joint_types, joint_pos_offsets, joint_vel_offsets, quaternion_order)
        return
    if joint_pos_offsets is not None or joint_vel_offsets is not None:
        raise ValueError("Named joint offsets require joint_types")
    if joint_positions.shape != joint_velocities.shape:
        raise ValueError("Joint position and velocity tensors must have identical shapes")
    if joint_positions.ndim != 2 or joint_positions.shape[1] != len(joint_names):
        raise ValueError("Joint state tensors must have shape (len(env_ids), len(joint_names))")
    if joint_positions.shape[0] != len(env_ids):
        raise ValueError("Joint state batch size must match env_ids")

    joint_ids = asset.find_joints(list(joint_names), preserve_order=True, as_proxy=True)[0].torch
    reset_rods = False
    ankle_names = tuple(name for name in AMP_JOINT_NAMES if "ankle" in name)
    if all(name in joint_names for name in ankle_names):
        columns = [joint_names.index(name) for name in ankle_names]
        zero_ankles = not (joint_positions[:, columns].abs() > 1e-6).any() and not (
            joint_velocities[:, columns].abs() > 1e-6
        ).any()
        reset_rods = zero_ankles and rod_joint_positions is None and rod_joint_velocities is None
        if not zero_ankles and rod_joint_positions is None:
            raise ValueError("Nonzero ankle RSI requires solved rod ball-joint positions and velocities")

    if (motor_joint_positions is None) != (motor_joint_velocities is None):
        raise ValueError("Cached motor joint positions and velocities must be supplied together")
    if (rod_joint_positions is None) != (rod_joint_velocities is None):
        raise ValueError("Rod joint positions and velocities must be supplied together")
    if motor_joint_positions is not None:
        expected_shape = (len(env_ids), len(MOTOR_JOINT_NAMES))
        if motor_joint_positions.shape != expected_shape or motor_joint_velocities.shape != expected_shape:
            raise ValueError(f"Cached motor joint state tensors must have shape {expected_shape}")

    _write_newton_joint_positions(asset, joint_names, joint_positions, env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_velocities, joint_ids=joint_ids, env_ids=env_ids)

    if motor_joint_positions is not None or motor_joint_velocities is not None:
        _write_newton_joint_positions(asset, MOTOR_JOINT_NAMES, motor_joint_positions, env_ids)
        motor_joint_ids = asset.find_joints(list(MOTOR_JOINT_NAMES), preserve_order=True, as_proxy=True)[0].torch
        asset.write_joint_velocity_to_sim_index(
            velocity=motor_joint_velocities, joint_ids=motor_joint_ids, env_ids=env_ids
        )
        if rod_joint_positions is not None:
            _write_newton_rod_states(asset, rod_joint_positions, rod_joint_velocities, env_ids)
        elif reset_rods:
            _reset_zero_ankle_rods(asset, env_ids)
        return

    name_to_column = {name: index for index, name in enumerate(joint_names)}
    motor_positions, motor_velocities, motor_names = [], [], []
    for side, start, motor_start in (("left", 0, 0), ("right", 6, 2)):
        ankle_names = (AMP_JOINT_NAMES[start + 4], AMP_JOINT_NAMES[start + 5])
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
        _write_newton_joint_positions(asset, motor_names, torch.cat(motor_positions, dim=-1), env_ids)
        asset.write_joint_velocity_to_sim_index(
            velocity=torch.cat(motor_velocities, dim=-1), joint_ids=motor_joint_ids, env_ids=env_ids
        )
    if rod_joint_positions is not None:
        _write_newton_rod_states(asset, rod_joint_positions, rod_joint_velocities, env_ids)
    elif reset_rods:
        _reset_zero_ankle_rods(asset, env_ids)


def set_validate(motion_dataset) -> torch.Tensor:
    """Offline preparation utility; never called by the training RSI reset path."""
    expected_names = list(AMP_JOINT_NAMES)
    if list(motion_dataset.joint_names or ()) != expected_names:
        raise ValueError("Parallel ankle validation requires the configured AMP joint order")

    state_masks = []
    motor_positions_by_motion = []
    motor_velocities_by_motion = []
    rod_positions_by_motion = []
    rod_velocities_by_motion = []
    from parallel_asset.mjcf_closed_chain import solve_mjcf_closed_chain_state

    mjcf_model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    for motion_index, motion in enumerate(motion_dataset.motions):
        source = motion["joint_pos"]
        # This one-time geometric solve must not depend on CUDA/TF32 settings.
        # Keep training tensors unchanged and return cached states in their dtype/device.
        positions = source.detach().to(device="cpu", dtype=torch.float64)
        velocities = motion["joint_vel"].detach().to(device="cpu", dtype=torch.float64)
        print(
            f"[AMP] Solving closed-chain RSI state for motion {motion_index + 1}/"
            f"{len(motion_dataset.motions)} ({positions.shape[0]} frames)",
            flush=True,
        )
        valid = torch.ones(positions.shape[0], dtype=torch.bool, device=positions.device)
        motion_motor_positions = []
        motion_motor_velocities = []
        for side, start in (("left", 4), ("right", 10)):
            ankle_position = positions[:, start : start + 2]
            ankle_velocity = velocities[:, start : start + 2]
            motor_position, position_valid = try_virtual_to_actual_ankle(
                ankle_position, side=side, tolerance=1e-12
            )
            motor_velocity, velocity_valid = try_virtual_to_actual_ankle_velocity(
                ankle_position, ankle_velocity, actual_position=motor_position, side=side
            )
            valid &= position_valid & velocity_valid
            motion_motor_positions.append(motor_position)
            motion_motor_velocities.append(motor_velocity)
        ankle_valid_count = int(valid.sum().item())
        motor_positions = torch.cat(motion_motor_positions, dim=-1)
        motor_velocities = torch.cat(motion_motor_velocities, dim=-1)
        rod_positions = torch.zeros((positions.shape[0], 4, 4), dtype=positions.dtype, device=positions.device)
        rod_positions[..., 3] = 1.0
        rod_velocities = torch.zeros((positions.shape[0], 4, 3), dtype=velocities.dtype, device=velocities.device)
        valid_ids = valid.nonzero(as_tuple=False).flatten()
        closure_valid = torch.zeros_like(valid)
        for chunk_ids in valid_ids.split(256):
            try:
                solved_pos, solved_vel = solve_mjcf_closed_chain_state(
                    mjcf_model,
                    positions[chunk_ids],
                    velocities[chunk_ids],
                    motor_positions[chunk_ids],
                    motor_velocities[chunk_ids],
                )
                rod_positions[chunk_ids] = solved_pos
                rod_velocities[chunk_ids] = solved_vel
                closure_valid[chunk_ids] = True
            except RuntimeError:
                # Isolate unreachable/singular frames so the transition mask can
                # discard them without losing neighboring feasible frames.
                for frame_id in chunk_ids:
                    frame_index = int(frame_id.item())
                    try:
                        solved_pos, solved_vel = solve_mjcf_closed_chain_state(
                            mjcf_model,
                            positions[frame_index : frame_index + 1],
                            velocities[frame_index : frame_index + 1],
                            motor_positions[frame_index : frame_index + 1],
                            motor_velocities[frame_index : frame_index + 1],
                        )
                    except RuntimeError:
                        continue
                    rod_positions[frame_index] = solved_pos[0]
                    rod_velocities[frame_index] = solved_vel[0]
                    closure_valid[frame_index] = True
        state_masks.append((valid & closure_valid).to(device=source.device))
        closed_frame_count = int((valid & closure_valid).sum().item())
        print(
            f"[AMP] Motion {motion_index + 1}: ankle-valid={ankle_valid_count}/"
            f"{positions.shape[0]}, rod-closed={int(closure_valid.sum().item())}/"
            f"{ankle_valid_count}, usable={closed_frame_count}/{positions.shape[0]}",
            flush=True,
        )
        motor_positions_by_motion.append(motor_positions.to(source))
        motor_velocities_by_motion.append(motor_velocities.to(source))
        rod_positions_by_motion.append(rod_positions.to(source))
        rod_velocities_by_motion.append(rod_velocities.to(source))

    transition_mask = torch.cat([valid[:-1] & valid[1:] for valid in state_masks])
    motion_dataset.set_validate(
        transition_mask,
        reference_state_fields={
            "motor_joint_pos": motor_positions_by_motion,
            "motor_joint_vel": motor_velocities_by_motion,
            "rod_joint_pos": rod_positions_by_motion,
            "rod_joint_vel": rod_velocities_by_motion,
        },
    )
    retained = int(transition_mask.sum().item())
    print(
        f"[AMP] Parallel ankle and rod closure validation retained "
        f"{retained} of {transition_mask.numel()} adjacent-frame transitions"
    )
    return transition_mask


def parallel_amp_joint_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the ordered AMP joint coordinates, including passive ankle pitch/roll."""
    asset: Articulation = env.scene[asset_cfg.name]
    return _joint_tensor(asset, AMP_JOINT_NAMES, "joint_pos")


def parallel_amp_joint_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the velocity counterpart of :func:`parallel_amp_joint_pos`."""
    asset: Articulation = env.scene[asset_cfg.name]
    return _joint_tensor(asset, AMP_JOINT_NAMES, "joint_vel")


def parallel_virtual_joint_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Compatibility alias for :func:`parallel_amp_joint_pos`."""
    return parallel_amp_joint_pos(env, asset_cfg)


def parallel_virtual_joint_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Compatibility alias for :func:`parallel_amp_joint_vel`."""
    return parallel_amp_joint_vel(env, asset_cfg)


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
    stiffness: float = 40.0
    ankle_stiffness: float = 20.0
    damping: float = 1.0
    stiffness_multiplier_range: tuple[float, float] = (0.9, 1.1)
    damping_multiplier_range: tuple[float, float] = (0.9, 1.1)
    motor_zero_offset_range: tuple[float, float] = (-0.035, 0.035)


class RandomizedMotorPositionAction(JointPositionAction):
    """Apply motor position targets with Chocolate-style reset randomization."""

    cfg: RandomizedMotorPositionActionCfg

    def __init__(self, cfg: RandomizedMotorPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._motor_zero_offsets = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._nominal_stiffness = torch.tensor(
            [cfg.ankle_stiffness if name in MOTOR_JOINT_NAMES else cfg.stiffness for name in self._joint_names],
            device=self.device,
        )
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
            damping=self.cfg.damping * kd_scale,
            joint_ids=self._joint_ids,
            env_ids=env_ids,
        )
        self._motor_zero_offsets[env_ids] = torch.empty(count, self.action_dim, device=self.device).uniform_(
            *self.cfg.motor_zero_offset_range
        )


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
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = _normalize_env_ids(env_ids, self.num_envs, self.device)
            self._raw_actions.zero_()
        else:
            env_ids = _normalize_env_ids(env_ids, self.num_envs, self.device)
            self._raw_actions[env_ids] = 0.0
        count = len(env_ids)
        self._kp[env_ids] = self.cfg.kp * torch.empty(count, 12, device=self.device).uniform_(*self.cfg.kp_scale_range)
        self._kd[env_ids] = self.cfg.kd * torch.empty(count, 12, device=self.device).uniform_(*self.cfg.kd_scale_range)
        self._virtual_joint_zero_offset[env_ids] = torch.empty(count, 12, device=self.device).uniform_(
            *self.cfg.virtual_joint_zero_offset_range
        )
