import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

SCRIPT_DIR = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import play_parallel_closed_chain as playback  # noqa: E402


def _write_motion(path: Path, *, include_rsi: bool = True) -> None:
    payload = {
        "fps": np.float32(50.0),
        "quaternion_order": np.asarray("wxyz"),
        "joint_names": np.asarray(["hinge_joint"]),
        "joint_types": np.asarray(["hinge"]),
        "joint_pos_offsets": np.asarray([0, 1]),
        "joint_pos": np.asarray([[0.05], [0.06]], dtype=np.float32),
        "body_names": np.asarray(["pelvis", "hinge_link", "ball_link"]),
        "body_pos_w": np.asarray(
            [[[1, 2, 3], [1, 2, 2], [1, 2, 1]], [[2, 3, 4], [2, 3, 3], [2, 3, 2]]],
            dtype=np.float32,
        ),
        "body_quat_w": np.tile(np.asarray([1, 0, 0, 0], dtype=np.float32), (2, 3, 1)),
        "closed_chain_converged": np.asarray([True, True]),
    }
    if include_rsi:
        payload.update(
            rsi_joint_names=np.asarray(["hinge_joint", "rod_ball_joint"]),
            rsi_joint_types=np.asarray(["hinge", "ball"]),
            rsi_joint_pos_offsets=np.asarray([0, 1, 5]),
            rsi_joint_pos=np.asarray(
                [[0.4, 1, 0, 0, 0], [0.7, 0.5, 0.5, 0.5, 0.5]], dtype=np.float32
            ),
            rsi_joint_vel_offsets=np.asarray([0, 1, 4]),
            rsi_joint_vel=np.zeros((2, 4), dtype=np.float32),
        )
    np.savez(path, **payload)


def _write_model(path: Path) -> None:
    path.write_text(
        """<mujoco model="minimal_parallel"><worldbody>
          <body name="pelvis"><freejoint name="root"/><geom type="sphere" size="0.1" mass="1"/>
            <body name="hinge_link" pos="0 0 -1"><joint name="hinge_joint" type="hinge"/><geom type="sphere" size="0.1" mass="1"/>
              <body name="ball_link" pos="0 0 -1"><joint name="rod_ball_joint" type="ball"/><geom type="sphere" size="0.1" mass="1"/></body>
            </body>
          </body>
        </worldbody></mujoco>"""
    )


def test_loader_uses_complete_rsi_state_and_rejects_amp_only_npz(tmp_path):
    source = tmp_path / "closed_chain.npz"
    amp_only = tmp_path / "amp_only.npz"
    _write_motion(source)
    _write_motion(amp_only, include_rsi=False)

    motion = playback.load_motion(source)

    assert motion["joint_names"] == ["hinge_joint", "rod_ball_joint"]
    assert motion["joint_pos"].shape == (2, 5)
    with pytest.raises(ValueError, match=r"complete rsi_joint_\*"):
        playback.load_motion(amp_only)


def test_apply_frame_sets_free_root_and_hinge_and_ball_qpos(tmp_path):
    motion_path, model_path = tmp_path / "motion.npz", tmp_path / "robot.xml"
    _write_motion(motion_path)
    _write_model(model_path)
    motion = playback.load_motion(motion_path)
    model = playback.build_model(model_path)
    data = mujoco.MjData(model)
    ranges = playback.joint_qpos_ranges(model, motion)

    playback.apply_frame(model, data, motion, ranges, frame_index=1)

    np.testing.assert_allclose(data.qpos[:7], [2, 3, 4, 1, 0, 0, 0])
    assert data.qpos[model.joint("hinge_joint").qposadr[0]] == pytest.approx(0.7)
    ball_start = model.joint("rod_ball_joint").qposadr[0]
    np.testing.assert_allclose(data.qpos[ball_start : ball_start + 4], [0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(data.qvel, 0.0)
    assert np.isfinite(data.xpos).all()


def test_playback_selects_sample_frames_without_interpolating_joint_quaternions():
    assert playback.frame_index_at_time(0.039, 0.02, 4) == 1
    assert playback.frame_index_at_time(99.0, 0.02, 4) == 3
