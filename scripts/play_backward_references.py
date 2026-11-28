"""Kinematic Viser playback of the exact backward AMP reference clips."""
import time
import argparse
from pathlib import Path
import mujoco
import numpy as np
import viser
from parallel_asset.resources import MJCF_PATH

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--motions", type=Path, required=True)
parser.add_argument("--port", type=int, default=8083)
args = parser.parse_args()
paths = sorted(args.motions.glob("amp_*backward*.npz"))
clips = {path.name: dict(np.load(path)) for path in paths}
spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
spec.body("pelvis").add_freejoint(name="reference_root")
model = spec.compile()
data = mujoco.MjData(model)
server = viser.ViserServer(host="0.0.0.0", port=args.port)
server.scene.add_grid("/ground", width=100, height=100, cell_size=.25, section_size=1)
server.gui.add_markdown("**后退参考数据原始关节回放**\n\nA026 / A033；无策略、无动力学步进。")
select = server.gui.add_dropdown("动作", options=list(clips), initial_value=next(n for n in clips if "A033" in n))
pause = server.gui.add_checkbox("暂停", initial_value=False)
speed = server.gui.add_slider("速度倍率", min=.1, max=2, step=.1, initial_value=1)
frame = server.gui.add_slider("帧", min=0, max=len(clips[select.value]["joint_pos"])-1, step=1, initial_value=0)
follow = server.gui.add_checkbox("跟随机器人", initial_value=True)
status = server.gui.add_markdown("")
recenter = server.gui.add_button("回到机器人")
state = {"changed": True}

@select.on_update
def change_clip(_):
    frame.max = len(clips[select.value]["joint_pos"])-1
    frame.value = 0
    state["changed"] = True

@server.on_client_connect
def camera(client):
    center = data.qpos[:3].copy()
    client.camera.position = center + np.array([1.5, 1.5, .8])
    client.camera.look_at = center + np.array([0., 0., -.15])

@recenter.on_click
def recenter_camera(_):
    for client in server.get_clients().values():
        camera(client)

handles = {}
for gid in range(model.ngeom):
    if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[gid]
        va, vn = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        fa, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        handles[gid] = server.scene.add_mesh_simple(f"/robot/{gid}", vertices=model.mesh_vert[va:va+vn].copy(),
                                                   faces=model.mesh_face[fa:fa+fn].copy(), color=(170,180,195))
last = time.monotonic()
cursor = 0.0
previous = np.zeros(3)
while True:
    now = time.monotonic()
    elapsed, last = now-last, now
    clip = clips[select.value]
    fps = float(clip["fps"])
    if state["changed"] or abs(int(cursor)-frame.value) > 1:
        cursor = float(frame.value)
        state["changed"] = False
    if not pause.value:
        cursor = (cursor+elapsed*fps*speed.value) % len(clip["joint_pos"])
        frame.value = int(cursor)
    index = int(frame.value)
    data.qpos[:] = model.qpos0
    data.qpos[:3] = clip["body_pos_w"][index, 0]
    data.qpos[:2] -= clip["body_pos_w"][0, 0, :2]
    quat = clip["body_quat_w"][index, 0]
    order = str(clip["quaternion_order"].item())
    data.qpos[3:7] = quat if order == "wxyz" else quat[[3,0,1,2]]
    for j, name in enumerate(clip["joint_names"]):
        lo, hi = clip["joint_pos_offsets"][j:j+2]
        values = clip["joint_pos"][index, lo:hi]
        if hi-lo == 4 and order == "xyzw":
            values = values[[3,0,1,2]]
        address = model.jnt_qposadr[model.joint(str(name)).id]
        data.qpos[address:address+hi-lo] = values
    mujoco.mj_kinematics(model, data)
    with server.atomic():
        for gid, handle in handles.items():
            q = np.empty(4)
            mujoco.mju_mat2Quat(q, data.geom_xmat[gid])
            handle.position = data.geom_xpos[gid].copy()
            handle.wxyz = q
        delta = data.qpos[:3]-previous
        if follow.value:
            for client in server.get_clients().values():
                client.camera.position = np.asarray(client.camera.position)+delta
                client.camera.look_at = np.asarray(client.camera.look_at)+delta
        previous = data.qpos[:3].copy()
    status.content = f"帧 **{index}/{len(clip['joint_pos'])-1}**；时间 **{index/fps:.2f}s**；采样率 **{fps:g}Hz**"
    time.sleep(.02)
