"""Temporary live sim2sim instrumentation; does not change the policy or physics."""
import atexit
import itertools
import os
from pathlib import Path
import time

import mujoco
import numpy as np
from robot_learning_lab_sim_infer import sim_hardware_node as node_module
from robot_learning_lab_sim_infer.dds.types import XboxInput
from robot_learning_lab_sim_infer.viser_mujoco import ViserMujocoRenderer

output = Path(os.environ['STALL_OUTPUT'])
rows = []
state = {'start': None, 'saved': False}
original_input = ViserMujocoRenderer.current_input
original_init = node_module.SimHardwareNode.__init__
corners = np.array(list(itertools.product((-1, 1), repeat=3)))


def save():
    if rows and not state['saved']:
        np.savez_compressed(output, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        state['saved'] = True
        print(f'[Stall capture] saved {len(rows)} frames: {output}', flush=True)


atexit.register(save)


def current_input(self):
    if state['start'] is None:
        state['start'] = time.monotonic()
    t = time.monotonic() - state['start']
    if t >= 112:
        return original_input(self)
    x = XboxInput(connected=True)
    x.button_x = t < 16
    x.button_a = 16 < t < 17
    x.button_b = 110 < t < 112
    x.left_stick_y = -.3/.7 if 20 <= t < 50 else -1. if 50 <= t < 80 else .3/.7 if 80 <= t < 110 else 0.
    return x


def init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    original_step = self._physics_step
    def step(model, data):
        original_step(model, data)
        if state['start'] is None or state['saved']:
            return
        t = time.monotonic() - state['start']
        if t >= 15 and not state.get('reset_done'):
            self.request_reset()
            state['reset_done'] = True
        if t >= 110:
            save()
            return
        feet = [model.geom(f'{side}_ankle_roll_link_collision_1').id for side in ('left', 'right')]
        heights, positions = [], []
        for gid in feet:
            v = data.geom_xpos[gid] + (corners * model.geom_size[gid]) @ data.geom_xmat[gid].reshape(3, 3).T
            heights.append([v[corners[:, 0] == 1, 2].min(), v[corners[:, 0] == -1, 2].min(), v[:, 2].min()])
            positions.append(data.geom_xpos[gid].copy())
        force = np.zeros((2, 2))
        self_contacts = 0
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            floor1 = model.geom_type[g1] == mujoco.mjtGeom.mjGEOM_PLANE
            floor2 = model.geom_type[g2] == mujoco.mjtGeom.mjGEOM_PLANE
            if not floor1 and not floor2:
                self_contacts += 1
            for f, gid in enumerate(feet):
                if (g1 == gid and floor2) or (g2 == gid and floor1):
                    local = data.geom_xmat[gid].reshape(3, 3).T @ (c.pos - data.geom_xpos[gid])
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(model, data, i, wrench)
                    force[f, 0 if local[0] > 0 else 1] += max(0., wrench[0])
        command = self._motor_command
        targets = {n: q for n, q in zip(command.joint_names, command.position)} if command else {}
        names = list(self.adapter.joint_names)
        rows.append(dict(wall_time=np.array(t), sim_time=np.array(data.time),
                         qpos=data.qpos.copy(), qvel=data.qvel.copy(), ctrl=data.ctrl.copy(),
                         target=np.array([targets.get(n, np.nan) for n in names]),
                         foot_heights=np.array(heights), foot_positions=np.array(positions),
                         foot_force=force, self_contacts=np.array(self_contacts),
                         motor_names=np.array(names)))
    self._physics_step = step


ViserMujocoRenderer.current_input = current_input
node_module.SimHardwareNode.__init__ = init
node_module.main()
