"""Newton native-coordinate handling owned by the AMP task interface."""

from types import SimpleNamespace

import torch
import warp as wp
import pytest

from isaaclab_newton.physics import NewtonManager

from parallel_training.tasks.amp.mdp import parallel_interface


def _fake_newton_asset(monkeypatch):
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
        num_instances=2,
        device="cpu",
        data=SimpleNamespace(_reset_pose=lambda: None, _reset_velocity=lambda: None),
    )
    return asset, state


def test_native_coordinate_read_write_and_partial_rod_reset(monkeypatch):
    asset, state = _fake_newton_asset(monkeypatch)
    read = parallel_interface._read_newton_joint_positions
    write = parallel_interface._write_newton_joint_positions
    reset_rods = parallel_interface._reset_zero_ankle_rods

    torch.testing.assert_close(read(asset, ("hip",)), torch.tensor([[0.0], [17.0]]))
    untouched_q = wp.to_torch(state.joint_q)[:17].clone()
    untouched_v = wp.to_torch(state.joint_qd)[:13].clone()
    write(asset, ("hip",), torch.tensor([[0.25]]), torch.tensor([1]))
    reset_rods(asset, torch.tensor([1]))
    torch.testing.assert_close(wp.to_torch(state.joint_q)[:17], untouched_q)
    torch.testing.assert_close(wp.to_torch(state.joint_qd)[:13], untouched_v)
    torch.testing.assert_close(
        wp.to_torch(state.joint_q)[18:].reshape(4, 4), torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(4, 1)
    )
    assert wp.to_torch(state.joint_qd)[14:].count_nonzero() == 0
    torch.testing.assert_close(read(asset, ("hip",))[1, 0], torch.tensor(0.25))


def test_newton_nonzero_ankle_writes_closed_chain_ball_state(monkeypatch):
    asset, state = _fake_newton_asset(monkeypatch)
    asset.find_joints = lambda names, **kwargs: (SimpleNamespace(torch=torch.arange(len(names))), None)
    monkeypatch.setattr(parallel_interface, "_write_newton_joint_positions", lambda *args: None)
    positions = torch.zeros((1, len(parallel_interface.VIRTUAL_JOINT_NAMES)))
    positions[0, 4] = 0.1
    rod_quaternions = torch.tensor(
        [[[0.1, 0.2, 0.3, 0.92736185]] * 4], dtype=torch.float32
    )
    rod_quaternions /= rod_quaternions.norm(dim=-1, keepdim=True)
    rod_velocities = torch.tensor([[[0.2, -0.1, 0.3]] * 4], dtype=torch.float32)
    asset.write_joint_velocity_to_sim_index = lambda **kwargs: None

    parallel_interface.set_articulation_joint_state(
        asset,
        parallel_interface.VIRTUAL_JOINT_NAMES,
        positions,
        torch.zeros_like(positions),
        torch.tensor([0]),
        motor_joint_positions=torch.zeros((1, len(parallel_interface.MOTOR_JOINT_NAMES))),
        motor_joint_velocities=torch.zeros((1, len(parallel_interface.MOTOR_JOINT_NAMES))),
        rod_joint_positions=rod_quaternions,
        rod_joint_velocities=rod_velocities,
    )

    native_q = wp.to_torch(state.joint_q).reshape(2, 17)
    native_qd = wp.to_torch(state.joint_qd).reshape(2, 13)
    expected_q = torch.cat(
        (
            torch.zeros((4, 3)),
            torch.ones((4, 1)),
        ),
        dim=-1,
    )
    expected_q[:, :3] = rod_quaternions[0, :, :3]
    expected_q[:, 3] = rod_quaternions[0, :, 3]
    torch.testing.assert_close(native_q[0, 1:17].reshape(4, 4), expected_q)
    torch.testing.assert_close(native_qd[0, 1:13].reshape(4, 3), rod_velocities[0])


def test_named_hinge_and_ball_state_uses_offsets_and_converts_wxyz_once(monkeypatch):
    asset, state = _fake_newton_asset(monkeypatch)
    before_q = wp.to_torch(state.joint_q).clone()
    before_v = wp.to_torch(state.joint_qd).clone()
    parallel_interface.set_articulation_joint_state(
        asset, ("left_ankle_rod_a_joint", "hip"),
        torch.tensor([[0.8, 0.6, 0., 0., 0.3]]), torch.tensor([[1., 2., 3., 0.4]]), torch.tensor([1]),
        joint_types=("ball", "hinge"), joint_pos_offsets=(0, 4, 5), joint_vel_offsets=(0, 3, 4),
        quaternion_order="wxyz",
    )
    torch.testing.assert_close(wp.to_torch(state.joint_q)[:17], before_q[:17])
    torch.testing.assert_close(wp.to_torch(state.joint_qd)[:13], before_v[:13])
    torch.testing.assert_close(wp.to_torch(state.joint_q)[17:22], torch.tensor([0.3, 0.6, 0., 0., 0.8]))
    torch.testing.assert_close(wp.to_torch(state.joint_qd)[13:17], torch.tensor([0.4, 1., 2., 3.]))
    torch.testing.assert_close(wp.to_torch(state.joint_q)[22:], before_q[22:])


def test_named_state_invalid_offsets_do_not_partially_write(monkeypatch):
    asset, state = _fake_newton_asset(monkeypatch)
    before = wp.to_torch(state.joint_q).clone()
    with pytest.raises(ValueError, match="offset"):
        parallel_interface.set_articulation_joint_state(
            asset, ("hip",), torch.zeros(1, 2), torch.zeros(1, 1), torch.tensor([0]),
            joint_types=("hinge",), joint_pos_offsets=(0, 2), joint_vel_offsets=(0, 1),
        )
    torch.testing.assert_close(wp.to_torch(state.joint_q), before)
