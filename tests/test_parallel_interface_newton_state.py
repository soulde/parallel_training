"""Newton native-coordinate handling owned by the AMP task interface."""

from types import SimpleNamespace

import torch
import warp as wp
import pytest

from isaaclab_newton.physics import NewtonManager

from parallel_asset.joints import ROD_JOINT_NAMES
from parallel_training.tasks.amp.mdp import parallel_interface


def _fake_newton_asset(monkeypatch):
    rod_names = list(ROD_JOINT_NAMES)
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
