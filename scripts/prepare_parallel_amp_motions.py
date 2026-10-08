#!/usr/bin/env python3
"""Prepare valid closed-chain SOMA clips for the local variable-DOF AMP loader."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _contiguous_valid_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open ranges of valid transitions, split at every invalid edge."""
    valid_ids = np.flatnonzero(mask.astype(bool))
    if valid_ids.size == 0:
        return []
    split_points = np.flatnonzero(np.diff(valid_ids) != 1) + 1
    runs = np.split(valid_ids, split_points)
    return [(int(run[0]), int(run[-1]) + 2) for run in runs]


def _prepare_motion(source: Path, output_dir: Path) -> int:
    with np.load(source, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}

    required = {
        "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
        "body_ang_vel_w", "body_names", "fps", "rsi_joint_names", "rsi_joint_types",
        "rsi_joint_pos_offsets", "rsi_joint_vel_offsets", "rsi_joint_pos", "rsi_joint_vel",
        "closed_chain_transition_valid", "quaternion_order",
    }
    missing = sorted(required - data.keys())
    if missing:
        raise ValueError(f"{source} is missing required closed-chain fields: {missing}")
    if str(data["quaternion_order"].item()) != "wxyz":
        raise ValueError(f"{source} uses an unsupported quaternion order")
    frame_count = data["joint_pos"].shape[0]
    if data["joint_vel"].shape[0] != frame_count or data["rsi_joint_pos"].shape[0] != frame_count:
        raise ValueError(f"{source} has inconsistent frame counts")
    if data["rsi_joint_vel"].shape[0] != frame_count:
        raise ValueError(f"{source} has inconsistent RSI frame counts")
    for name in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        if data[name].shape[0] != frame_count:
            raise ValueError(f"{source} has inconsistent {name} frame count")
    mask = np.asarray(data["closed_chain_transition_valid"], dtype=bool)
    if mask.shape != (frame_count - 1,):
        raise ValueError(f"{source} has an invalid closed-chain transition mask")

    joint_names = np.asarray(data["rsi_joint_names"])
    joint_types = np.asarray(data["rsi_joint_types"])
    pos_offsets = np.asarray(data["rsi_joint_pos_offsets"])
    vel_offsets = np.asarray(data["rsi_joint_vel_offsets"])
    if data["rsi_joint_pos"].shape[1] != int(pos_offsets[-1]):
        raise ValueError(f"{source} has invalid RSI position offsets")
    if data["rsi_joint_vel"].shape[1] != int(vel_offsets[-1]):
        raise ValueError(f"{source} has invalid RSI velocity offsets")

    count = 0
    for run_index, (start, stop) in enumerate(_contiguous_valid_runs(mask)):
        output = output_dir / f"amp_{source.stem}_valid_{run_index:03d}.npz"
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing prepared motion: {output}")
        frames = slice(start, stop)
        np.savez_compressed(
            output,
            schema_version=np.asarray("named-joints-v1"),
            quaternion_order=np.asarray("wxyz"),
            fps=data["fps"],
            joint_names=joint_names,
            joint_types=joint_types,
            joint_pos_offsets=pos_offsets,
            joint_vel_offsets=vel_offsets,
            joint_pos=data["rsi_joint_pos"][frames],
            joint_vel=data["rsi_joint_vel"][frames],
            body_names=data["body_names"],
            body_pos_w=data["body_pos_w"][frames],
            body_quat_w=data["body_quat_w"][frames],
            body_lin_vel_w=data["body_lin_vel_w"][frames],
            body_ang_vel_w=data["body_ang_vel_w"][frames],
        )
        count += 1
    return count


def _prepare_rsi_motion(source: Path, output_dir: Path) -> Path:
    """Write one complete source trajectory in the named-joints loader format."""
    with np.load(source, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    output = output_dir / f"rsi_{source.stem}.npz"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite RSI motion: {output}")
    np.savez_compressed(
        output,
        schema_version=np.asarray("named-joints-v1"),
        quaternion_order=np.asarray("wxyz"),
        fps=data["fps"],
        joint_names=data["rsi_joint_names"],
        joint_types=data["rsi_joint_types"],
        joint_pos_offsets=data["rsi_joint_pos_offsets"],
        joint_vel_offsets=data["rsi_joint_vel_offsets"],
        joint_pos=data["rsi_joint_pos"],
        joint_vel=data["rsi_joint_vel"],
        body_names=data["body_names"],
        body_pos_w=data["body_pos_w"],
        body_quat_w=data["body_quat_w"],
        body_lin_vel_w=data["body_lin_vel_w"],
        body_ang_vel_w=data["body_ang_vel_w"],
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--amp-dir", type=Path, required=True)
    parser.add_argument("--rsi-source-dir", type=Path, required=True)
    parser.add_argument("--rsi-dir", type=Path, required=True)
    args = parser.parse_args()

    sources = sorted(args.source_dir.glob("*.npz"))
    if not sources:
        raise FileNotFoundError(f"No NPZ motions found in {args.source_dir}")
    rsi_sources = sorted(args.rsi_source_dir.glob("*.npz"))
    if not rsi_sources:
        raise FileNotFoundError(f"No RSI source NPZ motions found in {args.rsi_source_dir}")
    args.amp_dir.mkdir(parents=True, exist_ok=True)
    args.rsi_dir.mkdir(parents=True, exist_ok=True)

    total_prepared = 0
    for source in sources:
        prepared = _prepare_motion(source, args.amp_dir)
        total_prepared += prepared
        print(f"{source.name}: prepared {prepared} valid clips", flush=True)

    total_rsi_frames = 0
    for source in rsi_sources:
        rsi_path = _prepare_rsi_motion(source, args.rsi_dir)
        with np.load(rsi_path, allow_pickle=False) as archive:
            total_rsi_frames += int(archive["joint_pos"].shape[0])
        print(f"{source.name}: prepared full RSI trajectory {rsi_path.name}", flush=True)
    print(
        f"Prepared {total_prepared} AMP clips and {len(rsi_sources)} full RSI trajectories "
        f"({total_rsi_frames} total frames)",
        flush=True,
    )


if __name__ == "__main__":
    main()
