"""Evaluate fresh action-rate trials with the same raw-policy gait protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
root = Path(__file__).resolve().parents[1]
log_root = root / "logs/rsl_rl/parallel_amp_motor_flat"
summaries = {}
for label, coefficient in (("baseline", -.001), ("reduced", -.0001), ("zero", 0.0)):
    candidates = [p for p in log_root.glob(f"*backward-ar-{label}-fresh-5000-*")
                  if (p / "model_4999.pt").is_file()]
    if not candidates:
        raise FileNotFoundError(f"No complete 5000-iteration trial: {label}")
    run = max(candidates, key=lambda p: p.stat().st_mtime)
    env_cfg = yaml.load((run / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    agent_cfg = yaml.load((run / "params/agent.yaml").read_text(), Loader=yaml.BaseLoader)
    assert float(env_cfg["rewards"]["action_rate"]["weight"]) == coefficient
    assert agent_cfg["resume"] == "false" and int(agent_cfg["max_iterations"]) == 5000
    checkpoint = run / "model_4999.pt"
    output = args.output / f"{label}.npz"
    environment = os.environ.copy()
    environment.update(PARALLEL_GAIT_DIAGNOSTIC_OUTPUT=str(output.resolve()),
                       PARALLEL_GAIT_MIRROR_MODE="original", PARALLEL_GAIT_PHASE_STEPS="1000",
                       PARALLEL_GAIT_COMMANDS="[[-0.3,0,0],[-0.5,0,0],[0.3,0,0]]")
    command = [sys.executable, str(root / "scripts/diagnose_backward_gait.py"),
               "--task", "ParallelTraining-Amp-Parallel-Motor-Flat", "--checkpoint", str(checkpoint),
               "--num_envs", "32", "--max_visible_envs", "32", "--visualizer", "none",
               "--device", "cuda:0", "--seed", "42",
               "env.events.reset_from_reference.params.terrain_clearance=0.0"]
    with (args.output / f"{label}.log").open("w") as stream:
        subprocess.run(command, cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
    data = np.load(output)
    metrics = []
    for phase in np.unique(data["phase"]):
        select = (data["phase"][:, 0] == phase) & (data["phase_step"][:, 0] >= 200)
        toe, heel = data["toe_z"][select], data["heel_z"][select]
        contact = (toe < .012) & (heel - toe > .025)
        resets = data["terminated"][select] | data["timeout"][select]
        contact &= (~resets)[..., None]
        command = data["command"][select][0, 0]
        velocity = data["root_v"][select]
        target = data["target"][select]
        # Samples are collected after env.step(), which may reset individual envs.
        # Exclude either side of a reset from finite differences so reset jumps
        # are not mistaken for policy target jitter.
        valid = ~resets
        valid_delta = valid[1:] & valid[:-1]
        valid_acceleration = valid[2:] & valid[1:-1] & valid[:-2]
        delta = np.diff(target, axis=0)[valid_delta]
        acceleration = np.diff(target, n=2, axis=0)[valid_acceleration] / .02**2
        record = {"command": command.tolist(), "toe_fraction_lr": contact.mean(axis=(0, 1)).tolist(),
                  "mean_env_absolute_toe_asymmetry": float(np.abs(contact.mean(axis=0)[:, 0] - contact.mean(axis=0)[:, 1]).mean()),
                  "linear_rmse": float(np.sqrt(np.mean((velocity[..., :2] - command[:2]) ** 2))),
                  "yaw_rmse": float(np.sqrt(np.mean((data["root_w"][select, :, 2] - command[2]) ** 2))),
                  "non_timeout_resets": int(data["terminated"][select].sum()),
                  "timeout_resets": int(data["timeout"][select].sum()),
                  "linear_rmse_xy": np.sqrt(np.mean((velocity[..., :2][valid] - command[:2]) ** 2, axis=0)).tolist(),
                  "valid_target_difference_samples": int(valid_delta.sum()),
                  "target_change_rms_rad": float(np.sqrt(np.mean(delta ** 2))),
                  "target_acceleration_rms_rad_s2": float(np.sqrt(np.mean(acceleration ** 2)))}
        for foot, side in enumerate(("left", "right")):
            knee_index = data["joint_names"].tolist().index(f"{side}_knee_joint")
            knee_speed = np.abs(data["qd"][select, :, knee_index])
            toe_support = contact[:, :, foot]
            # A diagnostic proxy, not a claim that every toe contact is a stall.
            # Report thresholds explicitly to keep comparisons interpretable.
            record[f"{side}_toe_support_knee_abs_speed_p50_rad_s"] = (
                float(np.median(knee_speed[toe_support])) if toe_support.any() else None)
            for threshold in (.1, .3):
                slow = toe_support & (knee_speed < threshold)
                record[f"{side}_toe_support_knee_speed_below_{threshold}_fraction"] = float(slow.mean())
            durations = []
            for env in range(contact.shape[1]):
                flags = np.r_[False, contact[:, env, foot], False].astype(int)
                durations.extend((np.flatnonzero(np.diff(flags) == -1) - np.flatnonzero(np.diff(flags) == 1)) * .02)
            record[f"{side}_toe_duration_p50_p95_max_s"] = np.percentile(durations, [50, 95, 100]).tolist() if durations else []
        metrics.append(record)
    summaries[label] = {"checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        "action_rate": coefficient, "metrics": metrics}
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"[Action-rate evaluation] {label}: {metrics}", flush=True)
