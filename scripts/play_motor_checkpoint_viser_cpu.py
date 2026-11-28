"""Play the historical direct-motor policy with MuJoCo CPU and Viser."""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import viser

from parallel_asset.joints import MOTOR_CONTROL_JOINT_NAMES
from parallel_asset.resources import MJCF_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    actor = torch.nn.Sequential(
        torch.nn.Linear(45, 512), torch.nn.ELU(), torch.nn.Linear(512, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(), torch.nn.Linear(128, 12),
    )
    actor.load_state_dict({k.removeprefix("mlp."): v for k, v in weights.items() if k.startswith("mlp.")})
    actor.eval()

    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    spec.body("pelvis").add_freejoint(name="play_root")
    for geom in spec.geoms:
        if geom.contype:
            geom.contype, geom.conaffinity = 1, 2
    spec.worldbody.add_geom(name="play_ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
                           size=[0, 0, 0.1], contype=2, conaffinity=1, friction=[1, .005, .0001])
    model = spec.compile()
    model.opt.timestep = .001
    model.opt.iterations = 32
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in MOTOR_CONTROL_JOINT_NAMES]
    qids, vids = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    limits = np.array([36 if "rocker" in n else 150 if "knee" in n else 90 for n in MOTOR_CONTROL_JOINT_NAMES])
    speeds = np.array([9 if "rocker" in n else 14 if "knee" in n else 13 for n in MOTOR_CONTROL_JOINT_NAMES])
    last_action = np.zeros(12, dtype=np.float32)
    pelvis = model.body("pelvis").id

    def reset():
        mujoco.mj_resetData(model, data)
        with np.load(Path("data/closed_chain_tuned_amp_20261008/amp_walk_forward_normal_004__A417_valid_000.npz")) as ref:
            for k, name in enumerate(ref["joint_names"].tolist()):
                jid = model.joint(name).id
                lo, hi = ref["joint_pos_offsets"][k:k + 2]
                start = model.jnt_qposadr[jid]
                data.qpos[start:start + hi - lo] = ref["joint_pos"][0, lo:hi]
            data.qpos[:3] = ref["body_pos_w"][0, 0]
            data.qpos[:2] = 0
            data.qpos[3:7] = ref["body_quat_w"][0, 0]
        mujoco.mj_forward(model, data)
        bottoms = []
        for gid in range(model.ngeom):
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX and model.geom_contype[gid]:
                bottoms.append(data.geom_xpos[gid, 2] - abs(data.geom_xmat[gid].reshape(3, 3)[2]) @ model.geom_size[gid])
        data.qpos[2] += .015 - min(bottoms)
        mujoco.mj_forward(model, data)
        last_action.fill(0)

    reset()
    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    server.scene.add_grid("/ground", width=200, height=200, cell_size=.25, section_size=1)
    server.gui.add_markdown(
        f"**Checkpoint: {args.checkpoint.name}**\n\n"
        f"Run: {args.checkpoint.parent.name}\n\n"
        "MuJoCo CPU; motor PD 80 / 2.5"
    )
    vx = server.gui.add_slider("Forward velocity", min=-.5, max=1.0, step=.05, initial_value=.5)
    vy = server.gui.add_slider("Lateral velocity", min=-.5, max=.5, step=.05, initial_value=0)
    yaw = server.gui.add_slider("Yaw velocity", min=-1., max=1., step=.05, initial_value=0)
    paused = server.gui.add_checkbox("Pause playback", initial_value=False)
    reset_button = server.gui.add_button("Reset robot")
    reset_requested = False

    @reset_button.on_click
    def request_reset(_):
        nonlocal reset_requested
        reset_requested = True

    @server.on_client_connect
    def set_camera(client):
        client.camera.position = (2.5, 2.5, 1.6)
        client.camera.look_at = (0., 0., .55)

    handles = {}
    for gid in range(model.ngeom):
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[gid]
        va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
        handles[gid] = server.scene.add_mesh_simple(
            f"/robot/geom_{gid}", vertices=model.mesh_vert[va:va + vn].copy(),
            faces=model.mesh_face[fa:fa + fn].copy(), color=(170, 180, 195),
        )
    print(f"PLAYBACK READY checkpoint={args.checkpoint} url=http://localhost:{args.port}", flush=True)
    while True:
        start = time.monotonic()
        if reset_requested:
            reset()
            reset_requested = False
        if not paused.value:
            rotation = data.xmat[pelvis].reshape(3, 3)
            obs = np.concatenate((data.qvel[3:6], rotation.T @ np.array([0., 0., -1.]),
                                  [vx.value, vy.value, yaw.value], data.qpos[qids], data.qvel[vids], last_action))
            with torch.inference_mode():
                last_action[:] = actor(torch.from_numpy(np.clip(obs, -100, 100).astype(np.float32))).numpy().clip(-100, 100)
            target = .5 * last_action
            for _ in range(4):
                vel = np.clip(data.qvel[vids], -2 * speeds, 2 * speeds)
                torque = np.clip(80 * (target - data.qpos[qids]) - 2.5 * data.qvel[vids],
                                 np.maximum(-limits, limits * (-1 - vel / speeds)),
                                 np.minimum(limits, limits * (1 - vel / speeds)))
                data.qfrc_applied[vids] = torque
                for _ in range(5):
                    mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if not np.isfinite(data.qpos).all() or data.xpos[pelvis, 2] < .2 or data.time > 40:
                reset()
        with server.atomic():
            for gid, handle in handles.items():
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, data.geom_xmat[gid])
                handle.position = data.geom_xpos[gid]
                handle.wxyz = quat
        time.sleep(max(0, .02 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
