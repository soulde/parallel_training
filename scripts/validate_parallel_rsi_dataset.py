#!/usr/bin/env python3
"""Run the same ankle and rod-closure validation used before AMP RSI training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from parallel_training.tasks.amp.mdp.parallel_interface import VIRTUAL_JOINT_NAMES, set_validate


class _ValidationDataset:
    def __init__(self, files: list[Path]) -> None:
        self.joint_names = list(VIRTUAL_JOINT_NAMES)
        self.motions = []
        for path in files:
            with np.load(path, allow_pickle=False) as motion:
                names = motion["joint_names"].tolist()
                if names != self.joint_names:
                    raise ValueError(f"{path.name}: joint_names do not match the parallel AMP contract")
                positions = np.asarray(motion["joint_pos"], dtype=np.float32)
                velocities = np.asarray(motion["joint_vel"], dtype=np.float32)
            if positions.ndim != 2 or positions.shape[1] != len(self.joint_names):
                raise ValueError(f"{path.name}: expected joint_pos shape (frames, 12)")
            if velocities.shape != positions.shape:
                raise ValueError(f"{path.name}: joint_vel shape does not match joint_pos")
            self.motions.append(
                {"joint_pos": torch.from_numpy(positions), "joint_vel": torch.from_numpy(velocities)}
            )

    def set_validate(self, transition_mask, reference_state_fields=None) -> None:
        self.transition_mask = transition_mask
        self.reference_state_fields = reference_state_fields or {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion_dir", type=Path, help="Directory containing expert motion NPZ files")
    args = parser.parse_args()
    files = sorted(args.motion_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No motion NPZ files found in {args.motion_dir}")

    dataset = _ValidationDataset(files)
    total_frames = sum(motion["joint_pos"].shape[0] for motion in dataset.motions)
    print(f"[RSI audit] files={len(files)} frames={total_frames} source={args.motion_dir}", flush=True)
    transition_mask = set_validate(dataset)

    cursor = 0
    retained_transitions = 0
    for path, motion in zip(files, dataset.motions, strict=True):
        transitions = motion["joint_pos"].shape[0] - 1
        retained = int(transition_mask[cursor : cursor + transitions].sum().item())
        retained_transitions += retained
        print(
            f"[RSI audit] {path.name}: frames={transitions + 1}, "
            f"valid_transitions={retained}/{transitions}",
            flush=True,
        )
        cursor += transitions

    for name in ("motor_joint_pos", "motor_joint_vel", "rod_joint_pos", "rod_joint_vel"):
        values = dataset.reference_state_fields[name]
        assert len(values) == len(files)
        assert all(torch.isfinite(value).all() for value in values), f"non-finite values in {name}"
    print(
        f"[RSI audit] COMPLETE retained={retained_transitions}/"
        f"{transition_mask.numel()} transitions",
        flush=True,
    )
    if retained_transitions == 0:
        raise RuntimeError("No feasible closed-chain RSI transitions remain")


if __name__ == "__main__":
    main()
