"""MuJoCo-independent closed-loop ankle kinematics.

The constants are copied from the ankle part of the sim2sim MJCF in SI units.
The implementation intentionally uses only NumPy and fixed-size arrays so the
same equations map directly to the accompanying C++17 implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


def _rotate(axis: Array, angle: float, vector: Array) -> Array:
    """Rotate a 3-vector around an axis using Rodrigues' formula."""
    cosine, sine = np.cos(angle), np.sin(angle)
    return cosine * vector + sine * np.cross(axis, vector) + (1.0 - cosine) * axis * np.dot(axis, vector)


@dataclass(frozen=True)
class _Geometry:
    motor_origin: Array
    motor_axis: Array
    rod_ball_center: Array
    foot_anchor: Array
    rod_length: Array
    pitch_origin: Array
    pitch_axis: Array
    roll_origin: Array
    roll_rotation: Array
    roll_axis: Array
    virtual_limits: Array
    motor_limits: Array


_ROLL_ROTATION = np.array(((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)), dtype=np.float64)


def _geometry(side: str) -> _Geometry:
    if side == "left":
        return _Geometry(
            motor_origin=np.array(((0.0, 0.12, -0.007), (0.0, 0.19, 0.035))),
            motor_axis=np.array(((0.0, 0.0, 1.0), (0.0, 0.0, -1.0))),
            rod_ball_center=np.array(((-0.04, 0.0017, -0.01), (-0.04, -0.0017, 0.013))),
            foot_anchor=np.array(((0.0, 0.0325, -0.0545), (0.0, -0.0325, -0.0545))),
            rod_length=np.array((0.1783, 0.1117)),
            pitch_origin=np.array((0.0, 0.3, 0.03)),
            pitch_axis=np.array((0.0, 0.0, 1.0)),
            roll_origin=np.array((0.0145, 0.0, -0.0145)),
            roll_rotation=_ROLL_ROTATION,
            roll_axis=np.array((0.0, 0.0, -1.0)),
            virtual_limits=np.array(((-0.43, 0.52), (-0.26, 0.26))),
            motor_limits=np.array(((-0.43, 0.52), (-0.52, 0.43))),
        )
    if side == "right":
        return _Geometry(
            motor_origin=np.array(((0.0, 0.12, 0.007), (0.0, 0.19, -0.035))),
            motor_axis=np.array(((0.0, 0.0, 1.0), (0.0, 0.0, -1.0))),
            rod_ball_center=np.array(((-0.04, 0.0017, 0.01), (-0.04, -0.0017, -0.013))),
            foot_anchor=np.array(((0.0, -0.0325, -0.0545), (0.0, 0.0325, -0.0545))),
            rod_length=np.array((0.1783, 0.1117)),
            pitch_origin=np.array((0.0, 0.3, -0.03)),
            pitch_axis=np.array((0.0, 0.0, 1.0)),
            roll_origin=np.array((0.0145, 0.0, 0.0145)),
            roll_rotation=_ROLL_ROTATION,
            roll_axis=np.array((0.0, 0.0, 1.0)),
            virtual_limits=np.array(((-0.43, 0.52), (-0.26, 0.26))),
            motor_limits=np.array(((-0.43, 0.52), (-0.52, 0.43))),
        )
    raise ValueError("side must be 'left' or 'right'")


class AnkleFK:
    """Fixed-size two-DOF ankle FK, velocity and virtual-work mapping."""

    def __init__(self, side: str):
        self.side = side
        self.geometry = _geometry(side)

    def constraint_terms(self, motor_q: Array, virtual_q: Array) -> tuple[Array, Array, Array]:
        """Return rod residuals and derivatives ``(F, dF/dqm, dF/dqv)``."""
        motor_q = np.asarray(motor_q, dtype=np.float64)
        virtual_q = np.asarray(virtual_q, dtype=np.float64)
        if motor_q.shape != (2,) or virtual_q.shape != (2,):
            raise ValueError("motor_q and virtual_q must have shape (2,)")
        g = self.geometry
        arm = np.array([_rotate(g.motor_axis[i], motor_q[i], g.rod_ball_center[i]) for i in range(2)])
        rocker = g.motor_origin + arm
        motor_derivative = np.array([np.cross(g.motor_axis[i], arm[i]) for i in range(2)])
        roll_arm = np.array([_rotate(g.roll_axis, virtual_q[1], anchor) for anchor in g.foot_anchor])
        pitch_local = np.array([g.roll_origin + g.roll_rotation @ roll_arm[i] for i in range(2)])
        pitch_arm = np.array([_rotate(g.pitch_axis, virtual_q[0], point) for point in pitch_local])
        foot = np.array([g.pitch_origin + pitch_arm[i] for i in range(2)])
        dp = np.array([np.cross(g.pitch_axis, pitch_arm[i]) for i in range(2)])
        dr_local = np.array([g.roll_rotation @ np.cross(g.roll_axis, roll_arm[i]) for i in range(2)])
        dr = np.array([_rotate(g.pitch_axis, virtual_q[0], dr_local[i]) for i in range(2)])
        delta = foot - rocker
        residual = 0.5 * (np.sum(delta * delta, axis=1) - g.rod_length**2)
        fm = np.diag(-np.sum(delta * motor_derivative, axis=1))
        fv = np.column_stack((np.sum(delta * dp, axis=1), np.sum(delta * dr, axis=1)))
        return residual, fm, fv

    def solve(
        self,
        motor_q: Array,
        initial_virtual_q: Array | None = None,
        max_iterations: int = 30,
        tolerance: float = 1e-10,
    ) -> Array:
        """Solve the two rod constraints on the continuous assembly branch."""
        motor_q = np.asarray(motor_q, dtype=np.float64)
        g = self.geometry
        if motor_q.shape != (2,):
            raise ValueError("motor_q must have shape (2,)")
        if np.any(motor_q < g.motor_limits[:, 0]) or np.any(motor_q > g.motor_limits[:, 1]):
            raise ValueError("motor position outside MJCF limits")
        q = np.zeros(2) if initial_virtual_q is None else np.array(initial_virtual_q, dtype=np.float64, copy=True)
        for _ in range(max_iterations):
            residual, _, fv = self.constraint_terms(motor_q, q)
            if np.max(np.abs(residual)) < tolerance:
                return q
            q -= np.clip(np.linalg.solve(fv, residual), -0.15, 0.15)
            q = np.clip(q, g.virtual_limits[:, 0], g.virtual_limits[:, 1])
        residual, _, _ = self.constraint_terms(motor_q, q)
        if not np.isfinite(q).all() or np.max(np.abs(residual)) >= tolerance:
            raise RuntimeError("ankle FK failed: unreachable pose, branch mismatch or singularity")
        return q

    def jacobian(self, motor_q: Array, virtual_q: Array | None = None) -> Array:
        """Return ``J = d(virtual_q)/d(motor_q)``."""
        virtual_q = self.solve(motor_q) if virtual_q is None else np.asarray(virtual_q, dtype=np.float64)
        _, fm, fv = self.constraint_terms(motor_q, virtual_q)
        return -np.linalg.solve(fv, fm)

    def virtual_velocity(self, motor_q: Array, motor_dq: Array, virtual_q: Array | None = None) -> Array:
        return self.jacobian(motor_q, virtual_q) @ np.asarray(motor_dq, dtype=np.float64)

    def motor_torque(self, motor_q: Array, virtual_q: Array, virtual_torque: Array) -> Array:
        """Map virtual torque to motor torque using power conjugacy."""
        return self.jacobian(motor_q, virtual_q).T @ np.asarray(virtual_torque, dtype=np.float64)
