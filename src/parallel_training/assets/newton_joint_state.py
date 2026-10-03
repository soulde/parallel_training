"""Native coordinate adapter for Newton articulations containing ball joints."""

import re

import torch


def is_newton_asset(asset) -> bool:
    return type(asset).__module__.startswith("isaaclab_newton.")


def _native_layout(asset):
    from isaaclab_newton.physics import NewtonManager

    model = NewtonManager.get_model()
    cached = getattr(asset, "_parallel_native_layout", None)
    if cached is None or cached[0] is not model:
        starts = model.joint_q_start.numpy()
        velocity_starts = model.joint_qd_start.numpy()
        layout = {}
        for index, label in enumerate(model.joint_label):
            match = re.search(r"/env_(\d+)/Robot/", label)
            if match:
                name = label.rsplit("/", 1)[-1]
                layout[(int(match[1]), name)] = (int(starts[index]), int(velocity_starts[index]))
        cached = (model, layout, {})
        asset._parallel_native_layout = cached
    return NewtonManager, cached


def _indices(asset, names, field):
    manager, (_, layout, tensors) = _native_layout(asset)
    key = (tuple(names), field)
    if key not in tensors:
        offset = 0 if field == "joint_pos" else 1
        tensors[key] = torch.tensor(
            [[layout[(env, name)][offset] for name in names] for env in range(asset.num_instances)],
            dtype=torch.long, device=asset.device,
        )
    return manager, tensors[key]


def read_positions(asset, names):
    import warp as wp

    manager, indices = _indices(asset, names, "joint_pos")
    return wp.to_torch(manager.get_state_0().joint_q)[indices]


def write_positions(asset, names, positions, env_ids):
    import warp as wp

    manager, indices = _indices(asset, names, "joint_pos")
    wp.to_torch(manager.get_state_0().joint_q)[indices[env_ids]] = positions
    asset.data._reset_pose()


def reset_zero_ankle_rods(asset, env_ids):
    """Restore all four ball quaternions and rates for an explicitly validated zero ankle pose."""
    import warp as wp

    names = tuple(f"{side}_ankle_rod_{chain}_joint" for side in ("left", "right") for chain in "ab")
    manager, q_indices = _indices(asset, names, "joint_pos")
    _, v_indices = _indices(asset, names, "joint_vel")
    state = manager.get_state_0()
    q = wp.to_torch(state.joint_q)
    v = wp.to_torch(state.joint_qd)
    q_indices = q_indices[env_ids]
    v_indices = v_indices[env_ids]
    # Native Newton ball quaternions are xyzw; scalar DOF writers are not used.
    q[q_indices[..., None] + torch.arange(4, device=asset.device)] = torch.tensor(
        [0.0, 0.0, 0.0, 1.0], device=asset.device, dtype=q.dtype
    )
    v[v_indices[..., None] + torch.arange(3, device=asset.device)] = 0.0
    asset.data._reset_pose()
    asset.data._reset_velocity()
