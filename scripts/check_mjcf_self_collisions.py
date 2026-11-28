"""Check effective MuJoCo self contacts at zero pose and every reference frame."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from parallel_asset.resources import MJCF_PATH

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, default=MJCF_PATH)
parser.add_argument("--motions", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
model = mujoco.MjModel.from_xml_path(str(args.model))
state = mujoco.MjData(model)
records = {}


def check(source, frame):
    mujoco.mj_fwdPosition(model, state)
    hits = {}
    for contact in state.contact:
        if contact.dist >= -1e-7:
            continue
        ids = tuple(sorted(int(g) for g in contact.geom))
        if any(model.geom_bodyid[g] == 0 for g in ids):
            continue
        if ids not in hits or contact.dist < hits[ids].dist:
            hits[ids] = contact
    result = []
    for ids, contact in hits.items():
        names = tuple(model.geom(g).name for g in ids)
        depth = float(-contact.dist * 1000)
        result.append({"geoms": names, "depth_mm": depth})
        entry = records.setdefault(names, {
            "geom_a": names[0], "geom_b": names[1],
            "body_a": model.body(int(model.geom_bodyid[ids[0]])).name,
            "body_b": model.body(int(model.geom_bodyid[ids[1]])).name,
            "penetrating_frames": 0, "max_depth_mm": 0.0,
        })
        entry["penetrating_frames"] += 1
        if depth > entry["max_depth_mm"]:
            entry.update(max_depth_mm=depth, worst_source=source, worst_frame=frame,
                         contact_position_w=contact.pos.tolist())
    return sorted(result, key=lambda r: -r["depth_mm"])


zero = check("zero_pose", 0)
sources = []
total = 0
for path in sorted(args.motions.glob("amp_*.npz")):
    with np.load(path) as motion:
        blocks = []
        for j, name in enumerate(motion["joint_names"]):
            joint = model.joint(str(name)).id
            start, stop = map(int, motion["joint_pos_offsets"][j:j + 2])
            blocks.append((int(model.jnt_qposadr[joint]), start, stop))
        order = str(motion["quaternion_order"].item())
        count = len(motion["joint_pos"])
        for frame, positions in enumerate(motion["joint_pos"]):
            state.qpos[:] = model.qpos0
            for dst, start, stop in blocks:
                value = positions[start:stop]
                if stop - start == 4 and order == "xyzw":
                    value = value[[3, 0, 1, 2]]
                state.qpos[dst:dst + stop - start] = value
            check(path.name, frame)
        sources.append({"file": path.name, "frames": count,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        total += count
        print(f"Checked {path.name}: {count} frames", flush=True)
rows = sorted(records.values(), key=lambda r: -r["max_depth_mm"])
report = {"model": str(args.model), "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
          "motion_frames": total, "sources": sources, "zero_pose_contacts": zero, "pairs": rows,
          "scope": "Authored masks, default MuJoCo parent/welded-body filtering; no ground or dynamic stepping; all reference frames."}
(args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
with (args.output / "contacts.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["max_depth_mm"])
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({"frames": total, "zero_pose": zero, "pairs": rows}, indent=2))
