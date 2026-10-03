"""Geometry, analytic derivative, branch and virtual-work regression tests."""

import pytest
import torch

from parallel_training.assets.ankle_mapping import (
    actual_to_virtual_ankle,
    actual_to_virtual_ankle_velocity,
    ankle_constraint_terms,
    ankle_jacobian,
    try_ankle_jacobian,
    try_virtual_to_actual_ankle,
    try_virtual_to_actual_ankle_velocity,
    virtual_to_actual_ankle,
    virtual_to_actual_ankle_torque,
    virtual_to_actual_ankle_velocity,
)


@pytest.mark.parametrize("side", ["left", "right"])
def test_constraint_derivatives_match_autograd(side):
    m = torch.tensor([0.12, -0.08], dtype=torch.float64)
    v = torch.tensor([0.06, 0.1], dtype=torch.float64)
    _, fm, fv = ankle_constraint_terms(m, v, side)
    torch.testing.assert_close(
        fm, torch.autograd.functional.jacobian(lambda x: ankle_constraint_terms(x, v, side)[0], m)
    )
    torch.testing.assert_close(
        fv, torch.autograd.functional.jacobian(lambda x: ankle_constraint_terms(m, x, side)[0], v)
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_fk_jacobian_matches_central_difference(side):
    torch.manual_seed(10)
    m = (torch.rand(32, 2, dtype=torch.float64) - 0.5) * 0.3
    v = actual_to_virtual_ankle(m, side=side, tolerance=1e-13)
    assert ankle_constraint_terms(m, v, side)[0].abs().max() < 1e-13
    columns = []
    for direction in torch.eye(2, dtype=m.dtype) * 1e-5:
        plus = actual_to_virtual_ankle(m + direction, side=side, initial_position=v, tolerance=1e-14)
        minus = actual_to_virtual_ankle(m - direction, side=side, initial_position=v, tolerance=1e-14)
        columns.append((plus - minus) / 2e-5)
    torch.testing.assert_close(ankle_jacobian(m, v, side=side), torch.stack(columns, -1), atol=1e-7, rtol=1e-6)


def test_mirrored_geometry_has_same_joint_coordinate_mapping():
    m = torch.tensor([[0.0, 0.0], [0.12, -0.06], [-0.1, 0.14]], dtype=torch.float64)
    left = actual_to_virtual_ankle(m, side="left", tolerance=1e-13)
    right = actual_to_virtual_ankle(m, side="right", tolerance=1e-13)
    torch.testing.assert_close(left, right, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(ankle_jacobian(m, left), ankle_jacobian(m, right, side="right"), atol=1e-8, rtol=1e-8)
    expected = torch.tensor([[0.5, -0.5], [0.04 / 0.065, 0.04 / 0.065]], dtype=m.dtype)
    torch.testing.assert_close(ankle_jacobian(m[:1], left[:1])[0], expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_power_conjugacy_with_batch_dimensions(side):
    m = torch.full((2, 3, 2), 0.05, dtype=torch.float64)
    v = actual_to_virtual_ankle(m, side=side)
    velocity, torque = torch.randn_like(m), torch.randn_like(m)
    vv = actual_to_virtual_ankle_velocity(m, velocity, v, side=side)
    tm = virtual_to_actual_ankle_torque(torque, m, v, side=side)
    torch.testing.assert_close((tm * velocity).sum(-1), (torque * vv).sum(-1))


def test_unreachable_and_invalid_poses_are_rejected():
    with pytest.raises(ValueError):
        actual_to_virtual_ankle(torch.tensor([2.0, 0.0]))
    with pytest.raises(RuntimeError):
        actual_to_virtual_ankle(torch.tensor([0.5, 0.4], dtype=torch.float64))


@pytest.mark.parametrize("side", ["left", "right"])
def test_inverse_kinematics_recovers_motor_pose_and_velocity(side):
    motor = torch.tensor([[0.08, -0.06], [-0.1, 0.12]], dtype=torch.float64)
    virtual = actual_to_virtual_ankle(motor, side=side, tolerance=1e-13)
    recovered = virtual_to_actual_ankle(virtual, side=side, tolerance=1e-13)
    torch.testing.assert_close(recovered, motor, atol=1e-9, rtol=1e-9)

    motor_velocity = torch.tensor([[0.3, -0.2], [-0.1, 0.4]], dtype=torch.float64)
    virtual_velocity = actual_to_virtual_ankle_velocity(motor, motor_velocity, virtual, side=side)
    recovered_velocity = virtual_to_actual_ankle_velocity(virtual, virtual_velocity, side=side)
    torch.testing.assert_close(recovered_velocity, motor_velocity, atol=1e-7, rtol=1e-7)


def test_batched_inverse_kinematics_returns_a_per_pose_validity_mask():
    motor = torch.tensor([[0.08, -0.06], [0.1, 0.05]], dtype=torch.float64)
    valid_virtual = actual_to_virtual_ankle(motor, tolerance=1e-13)
    virtual = torch.stack((valid_virtual[0], torch.tensor([0.0, 0.5]), valid_virtual[1]))

    recovered, valid = try_virtual_to_actual_ankle(virtual, side="left", tolerance=1e-13)

    assert valid.tolist() == [True, False, True]
    torch.testing.assert_close(recovered[[0, 2]], motor, atol=1e-9, rtol=1e-9)


def test_batched_inverse_kinematics_velocity_validation_keeps_rows_aligned():
    motor = torch.tensor([[0.08, -0.06], [0.1, 0.05]], dtype=torch.float64)
    virtual = actual_to_virtual_ankle(motor, tolerance=1e-13)
    virtual = torch.cat((virtual, torch.tensor([[0.0, 0.5]], dtype=torch.float64)))
    virtual_velocity = torch.ones_like(virtual)

    motor_velocity, valid = try_virtual_to_actual_ankle_velocity(virtual, virtual_velocity, side="right")

    assert valid.tolist() == [True, True, False]
    assert torch.isfinite(motor_velocity).all()


def test_batched_jacobian_validation_rejects_nonfinite_rows_without_poisoning_valid_rows():
    motor = torch.tensor([[0.08, -0.06], [0.1, 0.05]], dtype=torch.float64)
    virtual = actual_to_virtual_ankle(motor, tolerance=1e-13)
    motor[1, 0] = torch.nan

    jacobian, valid = try_ankle_jacobian(motor, virtual)

    assert valid.tolist() == [True, False]
    assert torch.isfinite(jacobian).all()
