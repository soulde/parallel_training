#!/usr/bin/env python3
"""Create a one-frame, RSI-only NPZ pose using a source motion's name contract."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def create_zero_pose_dataset(reference_motion: Path, output_dir: Path, root_height: float) -> Path:
    """Write one zero-joint state without modifying the reference motion."""
    output_path = output_dir / "zero_pose.npz"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing RSI dataset: {output_path}")

    with np.load(reference_motion, allow_pickle=False) as source:
        required = {"fps", "joint_pos", "joint_names", "body_names"}
        missing = sorted(required - set(source.files))
        if missing:
            raise ValueError(f"Source motion is missing fields required to build RSI contract: {missing}")
        joint_names = np.asarray(source["joint_names"])
        body_names = np.asarray(source["body_names"])
        if joint_names.ndim != 1 or body_names.ndim != 1 or len(joint_names) == 0 or len(body_names) == 0:
            raise ValueError("Source joint_names and body_names must be non-empty one-dimensional arrays")
        source_joint_pos = np.asarray(source["joint_pos"])
        if source_joint_pos.ndim != 2 or source_joint_pos.shape[1] != len(joint_names):
            raise ValueError("Source joint_pos shape does not match joint_names")

        frame_count = 1
        body_count = len(body_names)
        root_position = np.zeros((frame_count, body_count, 3), dtype=np.float32)
        root_position[0, 0, 2] = root_height
        body_quaternion_w = np.zeros((frame_count, body_count, 4), dtype=np.float32)
        body_quaternion_w[..., 0] = 1.0
        zero_body_vector = np.zeros_like(root_position)
        dataset = {
            "fps": np.asarray(source["fps"], dtype=np.float32),
            "joint_pos": np.zeros((frame_count, len(joint_names)), dtype=np.float32),
            "joint_vel": np.zeros((frame_count, len(joint_names)), dtype=np.float32),
            "body_pos_w": root_position,
            "body_quat_w": body_quaternion_w,
            "body_lin_vel_w": zero_body_vector,
            "body_ang_vel_w": zero_body_vector.copy(),
            "joint_names": joint_names,
            "body_names": body_names,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **dataset)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-motion", type=Path, required=True, help="A compatible source SOMA NPZ")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or existing directory for zero_pose.npz")
    parser.add_argument(
        "--root-height",
        type=float,
        default=0.79,
        help="Pelvis height before the reset event's 0.03 m terrain clearance (default: 0.79 m)",
    )
    args = parser.parse_args()
    if not args.reference_motion.is_file():
        parser.error(f"reference motion does not exist: {args.reference_motion}")
    output_path = create_zero_pose_dataset(args.reference_motion, args.output_dir, args.root_height)
    print(f"Created one-frame RSI pose: {output_path}")


if __name__ == "__main__":
    main()
