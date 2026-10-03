"""Native qpos/DOF indexing and zero-RSI guard regression tests."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from isaaclab_newton.physics import NewtonManager

from parallel_training.assets.newton_joint_state import read_positions, reset_zero_ankle_rods, write_positions
from parallel_training.tasks.amp.mdp import parallel_interface


def test_native_coordinates_and_partial_reset_preserve_other_environment(monkeypatch):
    rod_names = [f"{side}_ankle_rod_{chain}_joint" for side in ("left", "right") for chain in "ab"]
    labels, qs, vs = [], [], []
    for env in range(2):
        for j, name in enumerate(["hip", *rod_names]):
            labels.append(f"/World/envs/env_{env}/Robot/Geometry/{name}")
            qs.append(env * 17 + (0 if j == 0 else 1 + (j - 1) * 4))
            vs.append(env * 13 + (0 if j == 0 else 1 + (j - 1) * 3))
    model = SimpleNamespace(
        joint_label=labels,
        joint_q_start=wp.array(qs, dtype=wp.int32, device="cpu"),
        joint_qd_start=wp.array(vs, dtype=wp.int32, device="cpu"),
    )
    state = SimpleNamespace(
        joint_q=wp.array(torch.arange(34, dtype=torch.float32).numpy(), device="cpu"),
        joint_qd=wp.array(torch.arange(26, dtype=torch.float32).numpy(), device="cpu"),
    )
    monkeypatch.setattr(NewtonManager, "get_model", lambda: model)
    monkeypatch.setattr(NewtonManager, "get_state_0", lambda: state)
    asset = SimpleNamespace(
        num_instances=2, device="cpu",
        data=SimpleNamespace(_reset_pose=lambda: None, _reset_velocity=lambda: None),
    )
    torch.testing.assert_close(read_positions(asset, ("hip",)), torch.tensor([[0.0], [17.0]]))
    untouched_q = wp.to_torch(state.joint_q)[:17].clone()
    untouched_v = wp.to_torch(state.joint_qd)[:13].clone()
    write_positions(asset, ("hip",), torch.tensor([[0.25]]), torch.tensor([1]))
    reset_zero_ankle_rods(asset, torch.tensor([1]))
    torch.testing.assert_close(wp.to_torch(state.joint_q)[:17], untouched_q)
    torch.testing.assert_close(wp.to_torch(state.joint_qd)[:13], untouched_v)
    torch.testing.assert_close(
        wp.to_torch(state.joint_q)[18:].reshape(4, 4), torch.tensor([[0., 0., 0., 1.]]).repeat(4, 1)
    )
    assert wp.to_torch(state.joint_qd)[14:].count_nonzero() == 0
    assert read_positions(asset, ("hip",))[1, 0] == 0.25


def test_nonzero_newton_ankle_rejected_before_state_write(monkeypatch):
    monkeypatch.setattr(parallel_interface, "is_newton_asset", lambda _: True)
    robot = SimpleNamespace(find_joints=lambda *a, **k: (SimpleNamespace(torch=torch.arange(12)), None))
    positions = torch.zeros((1, 12))
    positions[0, 4] = 0.1
    with pytest.raises(ValueError, match="only zero ankle"):
        parallel_interface.set_articulation_joint_state(
            robot, parallel_interface.VIRTUAL_JOINT_NAMES, positions, torch.zeros_like(positions), torch.tensor([0])
        )
