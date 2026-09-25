"""Parallel-training profile for robot_learning_lab_sim_infer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from robot_learning_lab_sim_infer import RuntimeState

_SIM2SIM_DIR = Path(__file__).resolve().parent / "sim2sim"
if str(_SIM2SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM2SIM_DIR))
import mujoco_parallel_sim2sim as parallel  # noqa: E402


class ParallelProfile:
    name = "parallel"
    obs_dim = 45
    action_dim = 12
    policy_dt = parallel.POLICY_DT
    decimation = parallel.DECIMATION

    def build_model(self):
        return parallel.build_model()

    def reset(self, model, data, state: RuntimeState) -> None:
        parallel.reset_simulation(model, data)
        state.values["command"] = np.zeros(3)
        state.action[:] = 0.0

    def observe(self, model, data, state: RuntimeState) -> np.ndarray:
        return parallel.make_observation(model, data, state.values["command"], state.action)

    def apply_action(self, model, data, action: np.ndarray, state: RuntimeState) -> None:
        parallel.apply_action(model, data, action)

    def handle_key(self, key: str, model, data, state: RuntimeState) -> bool:
        del model, data
        command = state.values["command"]
        increments = {
            "W": np.array([0.2, 0.0, 0.0]),
            "S": np.array([-0.2, 0.0, 0.0]),
            "Q": np.array([0.0, 0.2, 0.0]),
            "E": np.array([0.0, -0.2, 0.0]),
            "A": np.array([0.0, 0.0, 0.3]),
            "D": np.array([0.0, 0.0, -0.3]),
        }
        if key == "Z":
            command[:] = 0.0
            return True
        if key in increments:
            command[:] = np.clip(command + increments[key], [-1.0, -0.5, -1.0], [2.0, 0.5, 1.0])
            return True
        return False

    def camera_target(self, model, data) -> np.ndarray:
        del model
        return np.array([data.qpos[0], data.qpos[1], data.qpos[2] + 0.45])

    def overlay(self, model, data, state: RuntimeState) -> tuple[str, str]:
        body_id = model.body("pelvis").id
        rotation = np.asarray(data.xmat[body_id]).reshape(3, 3)
        linear_body = rotation.T @ np.asarray(data.qvel[:3])
        angular_body = np.asarray(data.qvel[3:6])
        command = state.values["command"]
        command_text = (
            "PARALLEL STAIRS\n"
            f"cmd vx: {command[0]:+.2f} m/s\n"
            f"cmd vy: {command[1]:+.2f} m/s\n"
            f"cmd yaw: {command[2]:+.2f} rad/s\n\n"
            "ROOT VELOCITY\n"
            f"vx: {linear_body[0]:+.2f} m/s\n"
            f"vy: {linear_body[1]:+.2f} m/s\n"
            f"vz: {linear_body[2]:+.2f} m/s\n"
            f"wx: {angular_body[0]:+.2f} rad/s\n"
            f"wy: {angular_body[1]:+.2f} rad/s\n"
            f"wz: {angular_body[2]:+.2f} rad/s"
        )
        controls_text = (
            "CONTROLS\n"
            "W/S  forward/back\n"
            "Q/E  left/right\n"
            "A/D  turn left/right\n"
            "Z    zero command\n"
            "R    reset robot\n"
            "Mouse left  rotate\n"
            "Mouse right zoom"
        )
        return command_text, controls_text


def create_profile() -> ParallelProfile:
    return ParallelProfile()
