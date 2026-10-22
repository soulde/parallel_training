"""Capture native Newton states around the first unstable physics step."""

from pathlib import Path
import os
import re
import time

import numpy as np
import torch
import warp as wp


def install_physics_recorder(action):
    """Instrument outside CUDA graph replay, without changing solver inputs."""
    from isaaclab_newton.physics import NewtonManager

    env = action._env
    original_step = env.sim.step
    history = []
    tick = 0
    speed_snapshot_saved = False
    model = NewtonManager.get_model()
    starts = model.joint_qd_start.numpy()
    if os.environ.get("PARALLEL_DUMP_NATIVE_LAYOUT") == "1":
        np.savez_compressed(
            Path(env.cfg.log_dir) / "native_model_layout.npz",
            joint_labels=np.asarray(model.joint_label), joint_X_c=model.joint_X_c.numpy(),
            joint_X_p=model.joint_X_p.numpy(), body_com=model.body_com.numpy(),
        )
    owners = np.full(len(NewtonManager.get_state_0().joint_qd), -1, dtype=np.int64)
    for i, label in enumerate(model.joint_label):
        match = re.search(r"/env_(\d+)/Robot/", label)
        if match:
            owners[starts[i]:starts[i + 1]] = int(match[1])
    # Generic free-root labels do not include env IDs; inherit the next robot joint's owner.
    for i, label in enumerate(model.joint_label[:-1]):
        if starts[i + 1] - starts[i] == 6 and owners[starts[i]] < 0:
            next_owner = owners[starts[i + 1]]
            if next_owner >= 0:
                owners[starts[i]:starts[i + 1]] = next_owner
    q_starts = model.joint_q_start.numpy()
    q_owners = np.full(len(NewtonManager.get_state_0().joint_q), -1, dtype=np.int64)
    for i in range(len(model.joint_label)):
        q_owners[q_starts[i]:q_starts[i + 1]] = owners[starts[i]]
    action._physics_reset_serial = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    action._physics_reset_tick = torch.zeros_like(action._physics_reset_serial)
    action._physics_tick = 0

    def snapshot():
        state = NewtonManager.get_state_0()
        return {
            "q": wp.to_torch(state.joint_q).detach().clone(),
            "qd": wp.to_torch(state.joint_qd).detach().clone(),
            "target": (action.processed_actions + action._motor_zero_offsets).detach().clone(),
            "reset_serial": action._physics_reset_serial.clone(),
            "reset_age": tick - action._physics_reset_tick,
        }

    def step_with_recording(*args, **kwargs):
        nonlocal tick, speed_snapshot_saved
        before = snapshot()
        result = original_step(*args, **kwargs)
        tick += 1
        action._physics_tick = tick
        after = snapshot()
        bad_q = ~torch.isfinite(after["q"])
        bad_qd = ~torch.isfinite(after["qd"])
        nonfinite = bool(bad_q.any()) or bool(bad_qd.any())
        speed_warning = not speed_snapshot_saved and bool((after["qd"].abs() > 200.0).any())
        if nonfinite or speed_warning:
            bad_ids = (bad_qd | (after["qd"].abs() > 200.0)).nonzero(as_tuple=False).flatten().cpu().numpy()
            bad_q_ids = bad_q.nonzero(as_tuple=False).flatten().cpu().numpy()
            env_ids = np.unique(np.concatenate((owners[bad_ids], q_owners[bad_q_ids])))
            env_ids = env_ids[env_ids >= 0]
            output = Path(env.cfg.log_dir) / f"physics_first_unstable_{time.time_ns()}.npz"
            fields = {"nonfinite": nonfinite, "env_ids": env_ids, "tick": tick, "joint_labels": np.asarray(model.joint_label),
                      "q_starts": model.joint_q_start.numpy(), "qd_starts": starts,
                      "joint_X_c": model.joint_X_c.numpy(), "joint_X_p": model.joint_X_p.numpy()}
            for prefix, values in [(f"history{i}", v) for i, v in enumerate(history)] + [("before", before), ("after", after)]:
                fields.update({f"{prefix}_{k}": v.cpu().numpy() for k, v in values.items()})
            for name, value in getattr(env, "_physics_rsi_reference", {}).items():
                fields[f"reference_{name}"] = value[env_ids.tolist()].cpu().numpy()
            fields["motor_names"] = np.asarray(action._joint_names)
            fields["stiffness"] = action._asset.data.joint_stiffness.torch.cpu().numpy()
            fields["damping"] = action._asset.data.joint_damping.torch.cpu().numpy()
            np.savez_compressed(output, **fields)
            print(f"[Physics diagnostic] tick={tick} env_ids={env_ids.tolist()} snapshot={output}", flush=True)
            if nonfinite:
                raise RuntimeError(f"Native physics state became nonfinite; saved {output}")
            speed_snapshot_saved = True
            print("[Physics diagnostic] Finite high-speed state recorded; continuing to capture actual nonfinite state.", flush=True)
        history.append(before)
        del history[:-2]
        return result

    env.sim.step = step_with_recording
