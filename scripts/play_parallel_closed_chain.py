#!/usr/bin/env python3
"""Play closed-chain motion NPZ files by assigning their complete RSI state."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from queue import SimpleQueue

import mujoco
import numpy as np

from parallel_asset.resources import get_asset_path

DEFAULT_MODEL = get_asset_path("description/mjcf/xpang_urdf_aligned.xml")


def _array(npz, key: str):
    if key not in npz:
        raise ValueError(f"NPZ missing required field: {key}")
    value = npz[key]
    return value.item() if value.ndim == 0 else value


def load_motion(path: str | Path) -> dict:
    """Load full-body samples; AMP feature joints are intentionally ignored."""
    with np.load(path, allow_pickle=False) as npz:
        required = (
            "rsi_joint_names", "rsi_joint_types", "rsi_joint_pos_offsets",
            "rsi_joint_pos", "body_names", "body_pos_w", "body_quat_w",
        )
        missing = [key for key in required if key not in npz]
        if missing:
            raise ValueError(
                "closed-chain playback requires complete rsi_joint_* state and body poses; "
                f"missing: {', '.join(missing)}"
            )
        names = [str(x) for x in _array(npz, "rsi_joint_names")]
        types = [str(x) for x in _array(npz, "rsi_joint_types")]
        offsets = np.asarray(_array(npz, "rsi_joint_pos_offsets"), dtype=int)
        positions = np.asarray(_array(npz, "rsi_joint_pos"), dtype=float)
        body_names = [str(x) for x in _array(npz, "body_names")]
        body_pos = np.asarray(_array(npz, "body_pos_w"), dtype=float)
        body_quat = np.asarray(_array(npz, "body_quat_w"), dtype=float)
        fps = float(_array(npz, "fps")) if "fps" in npz else 50.0
        quat_order = str(_array(npz, "quaternion_order")) if "quaternion_order" in npz else "wxyz"
        converged = np.asarray(npz["closed_chain_converged"], dtype=bool) if "closed_chain_converged" in npz else None

    if quat_order.lower() != "wxyz":
        raise ValueError(f"only wxyz quaternion order is supported, got {quat_order!r}")
    count = positions.shape[0]
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError(f"invalid fps: {fps}")
    if len(names) != len(types) or len(offsets) != len(names) + 1:
        raise ValueError("inconsistent RSI joint metadata")
    if positions.ndim != 2 or offsets[0] != 0 or offsets[-1] != positions.shape[1]:
        raise ValueError("invalid RSI joint position offsets/data")
    if body_pos.shape != (count, len(body_names), 3) or body_quat.shape != (count, len(body_names), 4):
        raise ValueError("body pose arrays do not match body_names and frame count")
    if body_names.count("pelvis") != 1:
        raise ValueError("body_names must contain exactly one pelvis for free-root playback")
    if converged is not None and converged.shape != (count,):
        raise ValueError("closed_chain_converged must contain one value per frame")
    return {
        "path": Path(path), "fps": fps, "joint_names": names, "joint_types": types,
        "joint_pos_offsets": offsets, "joint_pos": positions,
        "body_names": body_names, "body_pos": body_pos, "body_quat": body_quat,
        "converged": converged,
    }


def build_model(path: str | Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(path))
    pelvis = spec.body("pelvis")
    if pelvis is None:
        raise ValueError("MJCF must contain a pelvis body")
    if not any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in pelvis.joints):
        pelvis.add_freejoint(name="playback_root")
    spec.add_texture(
        name="playback_checker", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
        rgb1=[0.32, 0.36, 0.40], rgb2=[0.47, 0.51, 0.55],
    )
    floor_material = spec.add_material(
        name="playback_floor_material", texuniform=True, texrepeat=[2, 2],
        rgba=[1, 1, 1, 1], reflectance=0.05, specular=0.15, shininess=0.2,
    )
    floor_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "playback_checker"
    spec.worldbody.add_geom(
        name="playback_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[100, 100, 0.1], material="playback_floor_material", contype=0, conaffinity=0,
    )
    spec.worldbody.add_light(
        name="playback_key_light", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[-3, -4, 6], dir=[0.4, 0.5, -1], castshadow=True,
        diffuse=[0.8, 0.78, 0.74], specular=[0.3, 0.3, 0.3],
    )
    spec.worldbody.add_light(
        name="playback_fill_light", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[3, 2, 4], dir=[-0.5, -0.3, -1], castshadow=False,
        diffuse=[0.4, 0.44, 0.5], specular=[0.1, 0.1, 0.1],
    )
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.4, 0.4, 0.4]
    spec.visual.headlight.specular = [0.15, 0.15, 0.15]
    spec.visual.quality.shadowsize = 2048
    return spec.compile()


def joint_qpos_ranges(model: mujoco.MjModel, motion: dict) -> list[tuple[int, int, str]]:
    result = []
    for name, kind, start, stop in zip(
        motion["joint_names"],
        motion["joint_types"],
        motion["joint_pos_offsets"][:-1],
        motion["joint_pos_offsets"][1:],
        strict=True,
    ):
        try:
            joint = model.joint(name)
        except KeyError as exc:
            raise ValueError(f"RSI joint {name!r} does not exist in the MJCF") from exc
        expected = {
            "hinge": (mujoco.mjtJoint.mjJNT_HINGE, 1),
            "slide": (mujoco.mjtJoint.mjJNT_SLIDE, 1),
            "ball": (mujoco.mjtJoint.mjJNT_BALL, 4),
        }
        if kind not in expected or joint.type != expected[kind][0] or stop - start != expected[kind][1]:
            raise ValueError(f"RSI joint metadata mismatch for {name}: type={kind}, width={stop-start}")
        result.append((int(joint.qposadr[0]), int(joint.qposadr[0]) + int(stop - start), name))
    return result


def apply_frame(model, data, motion: dict, ranges, frame_index: int) -> None:
    pelvis = motion["body_names"].index("pelvis")
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if root_id < 0 or model.body_jntnum[root_id] == 0:
        raise ValueError("MJCF pelvis must have a freejoint root")
    root_joint = int(model.body_jntadr[root_id])
    if model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("MJCF pelvis root joint must be a freejoint")
    root_qpos = int(model.jnt_qposadr[root_joint])
    data.qpos[root_qpos : root_qpos + 3] = motion["body_pos"][frame_index, pelvis]
    data.qpos[root_qpos + 3 : root_qpos + 7] = motion["body_quat"][frame_index, pelvis]
    for start, end, name in ranges:
        i = motion["joint_names"].index(name)
        src = motion["joint_pos_offsets"][i]
        data.qpos[start:end] = motion["joint_pos"][frame_index, src : src + end - start]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def frame_index_at_time(elapsed: float, dt: float, count: int) -> int:
    return min(max(int(elapsed / dt), 0), count - 1)


def smooth_camera_lookat(current, target, elapsed: float, *, reset: bool = False) -> np.ndarray:
    """Damp camera tracking in wall time without filtering the motion itself."""
    target = np.asarray(target, dtype=float)
    if reset:
        return target.copy()
    current = np.asarray(current, dtype=float)
    alpha = -np.expm1(-max(0.0, elapsed) / np.array([0.15, 0.15, 0.3]))
    return current + alpha * (target - current)


def list_motions(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        paths = sorted(source.glob("*.npz"))
        if paths:
            return paths
    raise FileNotFoundError(f"no NPZ motion found at {source}")


def check_motions(paths: list[Path], model_path: Path) -> int:
    model = build_model(model_path)
    data = mujoco.MjData(model)
    frames_checked = 0
    for path in paths:
        motion = load_motion(path)
        ranges = joint_qpos_ranges(model, motion)
        if len(ranges) != len(motion["joint_names"]):
            raise ValueError(f"not all RSI joints are mapped for {path}")
        for frame in range(motion["joint_pos"].shape[0]):
            apply_frame(model, data, motion, ranges, frame)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.xpos).all():
                raise ValueError(f"non-finite MuJoCo state at {path.name} frame {frame}")
        valid = int(motion["converged"].sum()) if motion["converged"] is not None else -1
        suffix = f", converged={valid}/{motion['joint_pos'].shape[0]}" if valid >= 0 else ""
        print(f"OK {path.name}: {motion['joint_pos'].shape[0]} frames, {len(ranges)} RSI joints{suffix}")
        frames_checked += motion["joint_pos"].shape[0]
    print(f"Checked {len(paths)} motion(s), {frames_checked} frame(s).")
    return frames_checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path, help="an NPZ file or a directory of NPZ files")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--index", type=int, default=0, help="initial motion index in a directory")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-loop", action="store_true")
    parser.add_argument("--check", action="store_true", help="validate all frames without opening a viewer")
    args = parser.parse_args()
    paths = list_motions(args.motion)
    if args.check:
        check_motions(paths, args.model)
        return
    if args.speed <= 0:
        parser.error("--speed must be positive")
    if not 0 <= args.index < len(paths):
        parser.error(f"--index must be in [0, {len(paths)-1}]")
    model = build_model(args.model)
    data = mujoco.MjData(model)
    try:
        from mujoco import viewer as mj_viewer
    except ImportError as exc:
        raise SystemExit("MuJoCo viewer is unavailable; install the viewer dependencies") from exc

    from queue import Empty
    events = SimpleQueue()
    motion_index = args.index
    speed, paused, follow = args.speed, False, True
    motion_time = 0.0

    def select_motion():
        selected = load_motion(paths[motion_index])
        selected_ranges = joint_qpos_ranges(model, selected)
        print(f"[{motion_index + 1}/{len(paths)}] {paths[motion_index].name} | "
              f"{selected['joint_pos'].shape[0]} frames | {selected['fps']:g} fps", flush=True)
        return selected, selected_ranges

    motion, ranges = select_motion()
    apply_frame(model, data, motion, ranges, 0)
    with mj_viewer.launch_passive(model, data, key_callback=events.put,
                                  show_left_ui=False, show_right_ui=False) as viewer:
        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        viewer.cam.distance = 3.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        reset_camera = True
        previous = None
        while viewer.is_running():
            now = time.monotonic()
            elapsed = now - previous if previous is not None else 0.0
            previous = now
            reset_clock = False
            while True:
                try:
                    key = events.get_nowait()
                except Empty:
                    break
                if key in (ord("N"), ord("P")):
                    motion_index = (motion_index + (1 if key == ord("N") else -1)) % len(paths)
                    motion, ranges = select_motion()
                    motion_time, reset_clock = 0.0, True
                    reset_camera = True
                elif key == 32:
                    paused = not paused
                    reset_clock = True
                elif key in (262, 263):  # GLFW right/left
                    paused = True
                    frame = int(motion_time * motion["fps"]) + (1 if key == 262 else -1)
                    frame = min(max(frame, 0), motion["joint_pos"].shape[0] - 1)
                    motion_time = frame / motion["fps"]
                elif key == ord("R"):
                    motion_time, reset_clock = 0.0, True
                    reset_camera = True
                elif key in (ord("="), ord("+"), 334):
                    speed = min(speed * 2, 16)
                elif key in (ord("-"), 333):
                    speed = max(speed / 2, 0.0625)
                elif key == ord("F"):
                    follow = not follow
                    reset_camera = True
            if not paused and not reset_clock:
                duration = motion["joint_pos"].shape[0] / motion["fps"]
                motion_time += elapsed * speed
                if motion_time >= duration:
                    if args.no_loop:
                        motion_time = max(0.0, (motion["joint_pos"].shape[0] - 1) / motion["fps"])
                        paused = True
                    else:
                        motion_time %= duration
                        reset_camera = True
            frame = frame_index_at_time(motion_time, 1.0 / motion["fps"], motion["joint_pos"].shape[0])
            with viewer.lock():
                apply_frame(model, data, motion, ranges, frame)
            if follow:
                pelvis = motion["body_names"].index("pelvis")
                viewer.cam.lookat[:] = smooth_camera_lookat(
                    viewer.cam.lookat, motion["body_pos"][frame, pelvis], elapsed,
                    reset=reset_camera,
                )
                reset_camera = False
            viewer.set_texts((None, None,
                f"[{motion_index + 1}/{len(paths)}] {paths[motion_index].name}\n"
                f"Frame {frame + 1}/{motion['joint_pos'].shape[0]} | "
                f"{frame / motion['fps']:.2f}s | {speed:g}x | "
                f"{'PAUSED' if paused else 'PLAY / LOOP'}\n"
                "Space pause | N/P file | Left/Right frame | R restart\n"
                "+/- speed | F follow camera", ""))
            viewer.sync()
            time.sleep(max(0, 1 / 120 - (time.monotonic() - now)))


if __name__ == "__main__":
    main()
