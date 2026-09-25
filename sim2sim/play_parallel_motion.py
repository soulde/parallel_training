#!/usr/bin/env python3
"""Kinematic playback for Parallel AMP JSON or NPZ motion files."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from queue import SimpleQueue

import mujoco
import numpy as np
from mujoco_parallel_sim2sim import TRAIN_JOINT_ORDER, build_model


def load_motion(path: Path) -> tuple[np.ndarray, float]:
    """Load JSON ``Frames`` with [xyz, xyzw, 12 joints] layout."""
    with path.open() as stream:
        payload = json.load(stream)
    frames = np.asarray(payload["Frames"], dtype=np.float64)
    dt = float(payload["FrameDuration"])
    if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] != 19:
        raise ValueError(f"{path}: expected nonempty (N, 19) Frames, got {frames.shape}")
    if not np.isfinite(frames).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"{path}: non-finite frames or invalid FrameDuration")
    return frames, dt


def load_motion_npz(path: Path) -> tuple[np.ndarray, float]:
    """Load an Isaac-style NPZ with named joint positions and optional root pose."""
    payload = np.load(path, allow_pickle=False)
    joint_pos = np.asarray(payload["joint_pos"], dtype=np.float64)
    joint_names = [str(name) for name in payload["joint_names"]]
    if joint_pos.ndim != 2 or joint_pos.shape[1] != len(joint_names):
        raise ValueError(f"{path}: joint_pos and joint_names shape mismatch")
    frames = np.zeros((joint_pos.shape[0], 19), dtype=np.float64)
    frames[:, 3] = 1.0
    order = [joint_names.index(name) for name in TRAIN_JOINT_ORDER]
    frames[:, 7:] = joint_pos[:, order]
    if "body_pos_w" in payload and "body_quat_w" in payload:
        body_pos = np.asarray(payload["body_pos_w"], dtype=np.float64)
        body_quat_wxyz = np.asarray(payload["body_quat_w"], dtype=np.float64)
        body_index = list(payload["body_names"]).index("pelvis") if "pelvis" in payload["body_names"] else 0
        frames[:, :3] = body_pos[:, body_index]
        frames[:, 3:7] = body_quat_wxyz[:, body_index][:, [1, 2, 3, 0]]
    fps = float(payload["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: invalid fps")
    return frames, 1.0 / fps


def apply_frame(model, data, frame: np.ndarray) -> None:
    quat = frame[3:7]
    norm = np.linalg.norm(quat)
    if norm < 1e-12:
        raise ValueError("motion frame has a zero quaternion")
    data.qpos[:3] = frame[:3]
    quat_xyzw = quat / norm
    data.qpos[3:7] = quat_xyzw[[3, 0, 1, 2]]
    for index, name in enumerate(TRAIN_JOINT_ORDER):
        data.qpos[model.joint(name).qposadr[0]] = frame[7 + index]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def frame_at_time(frames: np.ndarray, time_s: float, dt: float) -> np.ndarray:
    if len(frames) == 1:
        return frames[0]
    position = np.clip(time_s / dt, 0, len(frames) - 1)
    lower = int(np.floor(position))
    upper = min(lower + 1, len(frames) - 1)
    blend = position - lower
    return frames[lower] * (1 - blend) + frames[upper] * blend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--check", action="store_true", help="Validate all frames without opening a window")
    args = parser.parse_args()
    files = sorted(path for path in args.folder.iterdir() if path.suffix.lower() in (".json", ".npz"))
    if not files:
        parser.error(f"No .json or .npz files in {args.folder}")
    model = build_model()
    data = mujoco.MjData(model)

    def load(path):
        return load_motion_npz(path) if path.suffix.lower() == ".npz" else load_motion(path)

    if args.check:
        count = 0
        for path in files:
            frames, _ = load(path)
            for frame in frames:
                apply_frame(model, data, frame)
                if not np.isfinite(data.xpos).all():
                    raise ValueError(f"{path}: non-finite body positions")
            count += len(frames)
        print(f"Validated {len(files)} files, {count} frames; named joint mapping OK.")
        return

    from mujoco import viewer

    events = SimpleQueue()
    index, motion_time, paused = 0, 0.0, False
    frames, dt = load(files[index])
    apply_frame(model, data, frames[0])
    with viewer.launch_passive(model, data, key_callback=events.put, show_left_ui=False, show_right_ui=False) as handle:
        handle.cam.distance = 2.5
        handle.cam.elevation = -15
        previous = time.monotonic()
        while handle.is_running():
            now = time.monotonic()
            elapsed, previous = now - previous, now
            while not events.empty():
                key = events.get()
                if key == 32:
                    paused = not paused
                elif key == ord("R"):
                    motion_time = 0.0
                elif key in (262, 263):
                    paused = True
                    motion_time = np.clip(motion_time + (1 if key == 262 else -1) * dt, 0, (len(frames) - 1) * dt)
            if not paused:
                duration = max((len(frames) - 1) * dt, dt)
                motion_time = (motion_time + elapsed * args.speed) % duration
            apply_frame(model, data, frame_at_time(frames, motion_time, dt))
            handle.sync()
            time.sleep(1 / 120)


if __name__ == "__main__":
    main()
