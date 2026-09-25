"""Tests for the MuJoCo-independent ankle FK and C++ portability layer."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "sim2sim"))
from ankle_fk import AnkleFK


@pytest.mark.parametrize("side", ["left", "right"])
def test_fk_reconstructs_the_two_rod_lengths(side):
    fk = AnkleFK(side)
    motor_q = np.array([0.12, -0.08])
    virtual_q = fk.solve(motor_q)

    residual, _, _ = fk.constraint_terms(motor_q, virtual_q)

    np.testing.assert_allclose(virtual_q, [0.1000673, 0.0248896], atol=1e-6)
    np.testing.assert_allclose(residual, 0.0, atol=1e-10)


def test_jacobian_and_velocity_are_independent_of_mujoco():
    fk = AnkleFK("left")
    motor_q = np.array([0.08, -0.04])
    virtual_q = fk.solve(motor_q)
    motor_dq = np.array([0.7, -0.3])

    virtual_dq = fk.virtual_velocity(motor_q, motor_dq, virtual_q)
    eps = 1e-6
    finite_difference = (fk.solve(motor_q + eps * motor_dq, virtual_q) - virtual_q) / eps

    np.testing.assert_allclose(virtual_dq, finite_difference, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        fk.motor_torque(motor_q, virtual_q, np.array([1.2, -0.7])) @ motor_dq,
        np.array([1.2, -0.7]) @ virtual_dq,
        atol=1e-10,
    )


def test_cpp_reference_compiles_and_matches_python_zero_pose(tmp_path):
    harness = tmp_path / "check_fk.cpp"
    harness.write_text(
        '#include "ankle_fk.hpp"\n'
        '#include <iostream>\n'
        'int main() { auto fk = parallel_ankle::AnkleFK::left(); '
        'auto q = fk.solve({0.12, -0.08}); std::cout << q[0] << " " << q[1]; }\n'
    )
    binary = tmp_path / "check_fk"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-I", "sim2sim", "sim2sim/ankle_fk.cpp", str(harness), "-o", str(binary)],
        check=True,
    )
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    cpp_q = np.fromstring(result.stdout, sep=" ")
    np.testing.assert_allclose(cpp_q, AnkleFK("left").solve([0.12, -0.08]), atol=1e-6)
