#!/usr/bin/env python3
"""Run a Parallel AMP policy in the standalone MuJoCo model.

The deployment contract matches ``ParallelAMPObservationsCfg.PolicyCfg``:
45 observations, 12 virtual joint actions, 50 Hz policy and 200 Hz physics.
The four virtual ankle torques are projected onto the two rocker motors per
leg using the same closed-loop Jacobian as the training-side interface.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

SIM2SIM_DIR = Path(__file__).resolve().parent
MODEL_PATH = SIM2SIM_DIR.parent / "src/parallel_training/assets/data/mjcf/xpang_urdf_aligned.xml"
sys.path.insert(0, str(SIM2SIM_DIR))
from ankle_fk import AnkleFK  # noqa: E402

TRAIN_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
DIRECT_JOINTS = TRAIN_JOINT_ORDER[:4] + TRAIN_JOINT_ORDER[6:10]
MOTOR_JOINTS = (
    "left_ankle_rocker_a_joint",
    "left_ankle_rocker_b_joint",
    "right_ankle_rocker_a_joint",
    "right_ankle_rocker_b_joint",
)
DEFAULT_JOINT_ANGLES = {name: 0.0 for name in TRAIN_JOINT_ORDER}
DEFAULT_JOINT_ANGLES["left_knee_joint"] = 0.45
DEFAULT_JOINT_ANGLES["right_knee_joint"] = 0.45
KP = 80.0
KD = 2.5
ACTION_SCALE = 0.35
EFFORT_LIMIT = 150.0
MOTOR_EFFORT_LIMIT = 36.0
SIM_DT = 0.005
DECIMATION = 4
POLICY_DT = SIM_DT * DECIMATION
OBS_CLIP = 100.0
ANKLE_FK = {"left": AnkleFK("left"), "right": AnkleFK("right")}


def build_model(step_height: float = 0.16, step_width: float = 0.31, platform: float = 3.0,
                span: float = 12.0, resolution: float = 0.05, num_steps: int = 6) -> mujoco.MjModel:
    """Load the robot into the default lit pyramid-stairs scene."""
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    pelvis = spec.body("pelvis")
    if pelvis is None:
        raise ValueError(f"MJCF model has no pelvis body: {MODEL_PATH}")
    if not any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in pelvis.joints):
        pelvis.add_freejoint(name="root")
    count = int(round(span / resolution)) + 1
    axis = np.linspace(-span / 2, span / 2, count)
    xx, yy = np.meshgrid(axis, axis)
    radius = np.maximum(np.abs(xx), np.abs(yy))
    level = np.clip(np.floor((radius - platform / 2) / step_width) + 1, 0, num_steps)
    height = (num_steps - level) * step_height
    terrain = (height / max(height.max(), 1e-9)).astype(np.float32)

    hfield = spec.add_hfield(
        name="parallel_stairs",
        nrow=count,
        ncol=count,
        content_type="binary",
        size=[span / 2, span / 2, num_steps * step_height, 0.1],
    )
    hfield.file = "parallel_stairs.bin"
    import struct

    spec.assets = {"parallel_stairs.bin": struct.pack("<ii", count, count) + terrain.flatten().tobytes()}

    stairs = spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="parallel_stairs",
        contype=1,
        conaffinity=1,
    )
    stairs.name = "stairs"
    plane = spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[30, 30, 0.1],
        pos=[0, 0, -0.05],
        contype=1,
        conaffinity=1,
    )
    plane.name = "ground"

    key_light = spec.worldbody.add_light()
    key_light.name = "key_light"
    key_light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    key_light.pos = [3.0, -4.0, 6.0]
    key_light.dir = [-0.3, 0.4, -1.0]
    key_light.diffuse = [0.85, 0.85, 0.85]
    key_light.ambient = [0.35, 0.35, 0.35]
    key_light.specular = [0.25, 0.25, 0.25]
    key_light.castshadow = 1

    fill_light = spec.worldbody.add_light()
    fill_light.name = "fill_light"
    fill_light.type = mujoco.mjtLightType.mjLIGHT_POINT
    fill_light.pos = [-3.0, 2.0, 4.0]
    fill_light.diffuse = [0.45, 0.45, 0.5]
    fill_light.ambient = [0.15, 0.15, 0.2]
    return spec.compile()


def _addresses(model: mujoco.MjModel, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    qpos = np.array([model.joint(name).qposadr[0] for name in names])
    qvel = np.array([model.joint(name).dofadr[0] for name in names])
    return qpos, qvel


def _virtual_state(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Read direct joints and reconstruct both virtual ankles from rocker motors."""
    direct_names = DIRECT_JOINTS
    q_idx, qd_idx = _addresses(model, direct_names)
    q = np.zeros(12)
    qd = np.zeros(12)
    q[[0, 1, 2, 3, 6, 7, 8, 9]] = data.qpos[q_idx]
    qd[[0, 1, 2, 3, 6, 7, 8, 9]] = data.qvel[qd_idx]
    for start, side, motor_names in (
        (4, "left", MOTOR_JOINTS[:2]),
        (10, "right", MOTOR_JOINTS[2:]),
    ):
        motor_q_idx, motor_qd_idx = _addresses(model, motor_names)
        motor_q = data.qpos[motor_q_idx]
        motor_qd = data.qvel[motor_qd_idx]
        virtual_q = ANKLE_FK[side].solve(motor_q)
        virtual_qd = ANKLE_FK[side].virtual_velocity(motor_q, motor_qd, virtual_q)
        q[start : start + 2] = virtual_q
        qd[start : start + 2] = virtual_qd
    return q, qd


def make_observation(model: mujoco.MjModel, data: mujoco.MjData, command, action) -> np.ndarray:
    """Build the 45-element policy observation using standalone ankle FK."""
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
    gravity_body = rotation.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    q, qd = _virtual_state(model, data)
    q_default = np.array([DEFAULT_JOINT_ANGLES[name] for name in TRAIN_JOINT_ORDER])
    observation = np.concatenate(
        (
            data.qvel[3:6] * 0.25,
            gravity_body,
            np.asarray(command, dtype=np.float64),
            q - q_default,
            qd * 0.05,
            np.asarray(action, dtype=np.float64),
        )
    )
    return np.clip(observation, -OBS_CLIP, OBS_CLIP)


def reset_simulation(model, data, start_height=0.85):
    """Reset root, virtual joints, passive rocker joints and policy state."""
    mujoco.mj_resetData(model, data)
    # Start on the outer flat section, matching the Chocolate stairs scene.
    data.qpos[:3] = [-4.0, 0.0, start_height]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for name, angle in DEFAULT_JOINT_ANGLES.items():
        data.qpos[model.joint(name).qposadr[0]] = angle
    mujoco.mj_forward(model, data)


def load_policy(checkpoint: Path, device: str = "cpu"):
    """Load an exported TorchScript actor for deployment."""
    try:
        actor = torch.jit.load(str(checkpoint), map_location=device)
        actor.eval()
        return actor
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Expected a TorchScript actor at {checkpoint}; export the policy before running sim2sim."
        ) from exc


def _virtual_torque(model, data, target: np.ndarray) -> np.ndarray:
    q, qd = _virtual_state(model, data)
    virtual_torque = KP * (target - q) - KD * qd
    actual_torque = np.zeros(12)
    actual_torque[[0, 1, 2, 3, 6, 7, 8, 9]] = virtual_torque[[0, 1, 2, 3, 6, 7, 8, 9]]
    for start, side, motor_names in ((4, "left", MOTOR_JOINTS[:2]), (10, "right", MOTOR_JOINTS[2:])):
        motor_idx, _ = _addresses(model, motor_names)
        motor = data.qpos[motor_idx]
        current = q[start : start + 2]
        projected = ANKLE_FK[side].motor_torque(motor, current, virtual_torque[start : start + 2])
        actual_torque[start : start + 2] = projected
    return actual_torque


def apply_action(model, data, action: np.ndarray):
    """Apply a virtual 12-DOF action to 8 direct and 4 rocker actuators."""
    target = np.array([DEFAULT_JOINT_ANGLES[name] for name in TRAIN_JOINT_ORDER]) + ACTION_SCALE * action
    torque = _virtual_torque(model, data, target)
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        joint_name = model.joint(joint_id).name
        index = TRAIN_JOINT_ORDER.index(joint_name) if joint_name in TRAIN_JOINT_ORDER else None
        if index is None:
            index = MOTOR_JOINTS.index(joint_name)
            torque_value = torque[[4, 5, 10, 11][index]]
            data.ctrl[actuator_id] = np.clip(torque_value, -MOTOR_EFFORT_LIMIT, MOTOR_EFFORT_LIMIT)
        else:
            data.ctrl[actuator_id] = np.clip(torque[index], -EFFORT_LIMIT, EFFORT_LIMIT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--steps", type=int, default=0, help="Stop after N policy steps; 0 means run until window closes."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = build_model()
    data = mujoco.MjData(model)
    actor = load_policy(args.checkpoint)
    reset_simulation(model, data)
    command = np.zeros(3)
    action = np.zeros(12)
    policy_step = 0

    if args.headless:
        while args.steps <= 0 or policy_step < args.steps:
            observation = make_observation(model, data, command, action)
            with torch.no_grad():
                action = actor(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)).numpy().ravel()
            for _ in range(DECIMATION):
                apply_action(model, data, action)
                mujoco.mj_step(model, data)
            policy_step += 1
        return

    from mujoco import viewer

    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as handle:
        handle.cam.distance = 2.5
        handle.cam.elevation = -15
        handle.cam.lookat[:] = [0, 0, 0.6]
        while handle.is_running() and (args.steps <= 0 or policy_step < args.steps):
            observation = make_observation(model, data, command, action)
            with torch.no_grad():
                action = actor(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)).numpy().ravel()
            for _ in range(DECIMATION):
                apply_action(model, data, action)
                mujoco.mj_step(model, data)
            policy_step += 1
            handle.sync()
            time.sleep(max(0, POLICY_DT - 0.001))


if __name__ == "__main__":
    main()
