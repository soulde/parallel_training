from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np


def test_zero_pose_generator_writes_one_frame_in_source_npz_contract(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source_path = tmp_path / "source.npz"
    output_dir = tmp_path / "zero_pose_rsi"
    joint_names = np.asarray([f"joint_{index}" for index in range(12)])
    body_names = np.asarray(["pelvis", "left_toe", "right_toe"])
    body_positions = np.zeros((2, len(body_names), 3), dtype=np.float32)
    np.savez(
        source_path,
        fps=np.float32(50.0),
        joint_pos=np.zeros((2, len(joint_names)), dtype=np.float32),
        joint_vel=np.zeros((2, len(joint_names)), dtype=np.float32),
        body_pos_w=body_positions,
        body_quat_w=np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, len(body_names), 1)),
        body_lin_vel_w=body_positions,
        body_ang_vel_w=body_positions,
        joint_names=joint_names,
        body_names=body_names,
    )

    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "create_zero_pose_rsi_dataset.py"),
            "--reference-motion",
            str(source_path),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with np.load(output_dir / "zero_pose.npz", allow_pickle=False) as data:
        assert data["joint_pos"].shape == (1, 12)
        assert data["joint_vel"].shape == (1, 12)
        assert np.array_equal(data["joint_pos"], np.zeros((1, 12), dtype=np.float32))
        assert np.array_equal(data["joint_vel"], np.zeros((1, 12), dtype=np.float32))
        assert data["body_pos_w"].shape == (1, 3, 3)
        assert np.isclose(data["body_pos_w"][0, 0, 2], 0.79)
        assert np.array_equal(
            data["body_quat_w"],
            np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (1, 3, 1)),
        )
        assert np.array_equal(data["joint_names"], joint_names)
        assert np.array_equal(data["body_names"], body_names)
