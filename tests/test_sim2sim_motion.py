"""Regression tests for kinematic motion playback helpers."""

import sys
from pathlib import Path

import mujoco
import numpy as np

SIM2SIM = Path(__file__).parents[1] / "sim2sim"
sys.path.insert(0, str(SIM2SIM))

import play_parallel_motion as playback  # noqa: E402


def test_frame_at_time_interpolates_and_clamps():
    frames = np.array([[0.0], [10.0], [20.0]])
    np.testing.assert_allclose(playback.frame_at_time(frames, 0.05, 0.1), [5.0])
    np.testing.assert_allclose(playback.frame_at_time(frames, 0.2, 0.1), [20.0])


def test_apply_frame_maps_named_joints_and_normalizes_xyzw_quaternion():
    model = playback.build_model()
    data = mujoco.MjData(model)
    frame = np.zeros(19)
    frame[:3] = [1, 2, 3]
    frame[3:7] = [0, 0, 0, 2]
    frame[7:] = np.arange(12) * 0.01

    playback.apply_frame(model, data, frame)

    np.testing.assert_allclose(data.qpos[:7], [1, 2, 3, 1, 0, 0, 0])
    for i, name in enumerate(playback.TRAIN_JOINT_ORDER):
        assert data.qpos[model.joint(name).qposadr[0]] == i * 0.01
