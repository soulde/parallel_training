"""Closed-loop ankle geometry from MJCF. J maps rocker rates to pitch/roll rates."""

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import torch

MJCF_PATH = Path(__file__).parent / "data/mjcf/xpang_urdf_aligned.xml"
ACTUAL_ANKLE_JOINT_NAMES = ("ankle_rocker_a", "ankle_rocker_b")
VIRTUAL_ANKLE_JOINT_NAMES = ("ankle_pitch", "ankle_roll")


def _rotate(axis, angle, vector):
    """Rodrigues rotation, with broadcastable leading dimensions."""
    c, s = angle.cos()[..., None], angle.sin()[..., None]
    axis, vector = torch.broadcast_tensors(axis, vector)
    return c * vector + s * torch.linalg.cross(axis, vector) + (1 - c) * axis * (axis * vector).sum(-1, keepdim=True)


def _vec(element, key="pos", default="0 0 0"):
    return torch.tensor([float(x) for x in element.get(key, default).split()], dtype=torch.float64)


def _rotation(body):
    if "quat" in body.attrib:
        q = _vec(body, "quat")
        w, x, y, z = q / q.norm()
        return torch.stack(
            (
                torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w))),
                torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w))),
                torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))),
            )
        )
    result = torch.eye(3, dtype=torch.float64)
    # MJCF intrinsic xyz convention: Rx @ Ry @ Rz.
    for axis, angle in zip(torch.eye(3, dtype=torch.float64), _vec(body, "euler"), strict=True):
        result = result @ _rotate(axis, angle, torch.eye(3, dtype=torch.float64)).T
    return result


@lru_cache(maxsize=16)
def ankle_geometry(side="left", device="cpu", dtype=torch.float64):
    """Extract SI geometry in the knee frame; cached tensors must not be mutated."""
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    root = ET.parse(MJCF_PATH).getroot()
    compiler = root.find("compiler")
    # MuJoCo defaults to intrinsic xyz when eulerseq is omitted.  The
    # generated MJCF intentionally omits this default attribute.
    if compiler.get("angle") != "radian" or compiler.get("eulerseq", "xyz") != "xyz":
        raise ValueError("Expected radian angles and intrinsic xyz Euler convention")
    knee = root.find(f".//body[@name='{side}_knee_link']")
    pitch = knee.find(f"body[@name='{side}_ankle_pitch_link']")
    roll = pitch.find(f"body[@name='{side}_ankle_roll_link']")
    bodies = [knee.find(f"body[@name='{side}_ankle_rocker_{chain}_link']") for chain in "ab"]
    joints = [body.find("joint") for body in (*bodies, pitch, roll)]
    for joint in joints:
        if joint.get("type") != "hinge" or float(joint.get("ref", "0")) != 0:
            raise ValueError("Expected zero-reference hinges")
    data = {
        "motor_body_origin_m": torch.stack([_vec(b) for b in bodies]),
        "motor_body_rotation": torch.stack([_rotation(b) for b in bodies]),
        "motor_joint_pivot_m": torch.stack([_vec(j) for j in joints[:2]]),
        "motor_axis": torch.stack([_vec(j, "axis") for j in joints[:2]]),
        "pitch_origin_m": _vec(pitch),
        "pitch_rotation": _rotation(pitch),
        "pitch_pivot_m": _vec(joints[2]),
        "pitch_axis": _vec(joints[2], "axis"),
        "roll_origin_m": _vec(roll),
        "roll_rotation": _rotation(roll),
        "roll_pivot_m": _vec(joints[3]),
        "roll_axis": _vec(joints[3], "axis"),
        "virtual_limits_rad": torch.stack([_vec(j, "range") for j in joints[2:]]),
        "motor_limits_rad": torch.stack([_vec(j, "range") for j in joints[:2]]),
    }
    pivots, anchors, lengths = [], [], []
    for chain, rocker in zip("ab", bodies, strict=True):
        rod = rocker.find(f"body[@name='{side}_ankle_rod_{chain}_link']")
        ball = rod.find("joint")
        if ball.get("type") != "ball":
            raise ValueError("Expected spherical rod joint")
        connect = root.find(f"equality/connect[@name='{side}_chain_{chain}']")
        rod_site = rod.find(f"site[@name='{connect.get('site1')}']")
        foot_site = roll.find(f"site[@name='{connect.get('site2')}']")
        pivots.append(_vec(rod) + _rotation(rod) @ _vec(ball))
        anchors.append(_vec(foot_site))
        lengths.append((_vec(rod_site) - _vec(ball)).norm())
    data.update(
        rod_ball_center_m=torch.stack(pivots), foot_anchor_m=torch.stack(anchors), rod_length_m=torch.stack(lengths)
    )
    for key in ("motor_axis", "pitch_axis", "roll_axis"):
        data[key] = data[key] / data[key].norm(dim=-1, keepdim=True)
    return {key: value.to(device=device, dtype=dtype) for key, value in data.items()}


def ankle_constraint_terms(motor_position, virtual_position, side="left"):
    """F, dF/dqm, dF/dqv for F_i=(|foot_i-rocker_i|²-L_i²)/2, in m²."""
    if motor_position.shape[-1] != 2 or virtual_position.shape[-1] != 2:
        raise ValueError("Ankle coordinates must have final dimension 2")
    g = ankle_geometry(side, str(motor_position.device), motor_position.dtype)
    arm = _rotate(g["motor_axis"], motor_position, g["rod_ball_center_m"] - g["motor_joint_pivot_m"])
    motor_local = g["motor_joint_pivot_m"] + arm
    rocker = g["motor_body_origin_m"] + (g["motor_body_rotation"] @ motor_local.unsqueeze(-1)).squeeze(-1)
    motor_derivative = (
        g["motor_body_rotation"] @ torch.linalg.cross(g["motor_axis"].expand_as(arm), arm).unsqueeze(-1)
    ).squeeze(-1)
    roll_arm = _rotate(g["roll_axis"], virtual_position[..., 1, None], g["foot_anchor_m"] - g["roll_pivot_m"])
    pitch_local = g["roll_origin_m"] + (g["roll_pivot_m"] + roll_arm) @ g["roll_rotation"].T
    pitch_arm = _rotate(g["pitch_axis"], virtual_position[..., 0, None], pitch_local - g["pitch_pivot_m"])
    foot = g["pitch_origin_m"] + (g["pitch_pivot_m"] + pitch_arm) @ g["pitch_rotation"].T
    dp = torch.linalg.cross(g["pitch_axis"].expand_as(pitch_arm), pitch_arm) @ g["pitch_rotation"].T
    dr_local = torch.linalg.cross(g["roll_axis"].expand_as(roll_arm), roll_arm) @ g["roll_rotation"].T
    dr = _rotate(g["pitch_axis"], virtual_position[..., 0, None], dr_local) @ g["pitch_rotation"].T
    delta = foot - rocker
    residual = 0.5 * ((delta * delta).sum(-1) - g["rod_length_m"].square())
    fm = torch.diag_embed(-(delta * motor_derivative).sum(-1))
    fv = torch.stack(((delta * dp).sum(-1), (delta * dr).sum(-1)), dim=-1)
    return residual, fm, fv


def actual_to_virtual_ankle(actual_position, *, side="left", initial_position=None, max_iterations=30, tolerance=1e-7):
    """Solve rod constraints near initial_position (default zero).

    Supply the previous solution to select a continuous assembly branch.
    Raises on out-of-limit or nonconverged poses; tolerance is in m².
    """
    q = torch.zeros_like(actual_position) if initial_position is None else initial_position.clone()
    g = ankle_geometry(side, str(actual_position.device), actual_position.dtype)
    if ((actual_position < g["motor_limits_rad"][:, 0]) | (actual_position > g["motor_limits_rad"][:, 1])).any():
        raise ValueError("Motor position outside MJCF limits")
    for _ in range(max_iterations):
        f, _, fv = ankle_constraint_terms(actual_position, q, side)
        if f.abs().max() < tolerance:
            break
        step = torch.linalg.solve(fv, f.unsqueeze(-1)).squeeze(-1).clamp(-0.15, 0.15)
        q = (q - step).clamp(g["virtual_limits_rad"][:, 0], g["virtual_limits_rad"][:, 1])
    f, _, _ = ankle_constraint_terms(actual_position, q, side)
    if not torch.isfinite(q).all() or not torch.isfinite(f).all() or f.abs().max() >= tolerance:
        raise RuntimeError("Ankle FK failed: unreachable pose, branch mismatch or singularity")
    return q


def ankle_jacobian(actual_position, virtual_position=None, *, side="left"):
    """J=dq_virtual/dq_motor=-solve(F_virtual,F_motor), shape [...,2,2].

    Passive simulation joint angles select the actual assembly branch. With
    nonzero closure error this is a local tangent approximation. Singular
    systems raise instead of silently returning a regularized map.
    """
    if virtual_position is None:
        virtual_position = actual_to_virtual_ankle(actual_position, side=side)
    _, fm, fv = ankle_constraint_terms(actual_position, virtual_position, side)
    return -torch.linalg.solve(fv, fm)


def actual_to_virtual_ankle_velocity(actual_position, actual_velocity, virtual_position=None, *, side="left"):
    return (ankle_jacobian(actual_position, virtual_position, side=side) @ actual_velocity.unsqueeze(-1)).squeeze(-1)


def virtual_to_actual_ankle_torque(virtual_torque, actual_position, virtual_position=None, *, side="left"):
    """Power-conjugate map before actuator saturation: tau_m=J.T tau_v."""
    j = ankle_jacobian(actual_position, virtual_position, side=side)
    return (j.transpose(-1, -2) @ virtual_torque.unsqueeze(-1)).squeeze(-1)
