"""Compare live motor pauses and toe support with kinematic training references."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('capture', type=Path)
parser.add_argument('--model', type=Path, required=True)
args = parser.parse_args()
d = np.load(args.capture / 'live.npz')
from robot_learning_lab_sim_infer.xml_adapter import XmlHardwareAdapter
model = XmlHardwareAdapter(args.model, floating_base=True, root_body='pelvis', initial_root_height=.82, ground_plane=True).build_model()
assert model.nq == d['qpos'].shape[1], 'Capture/model joint layout mismatch'
names = d['motor_names'][0].tolist()
corners = np.array(list(itertools.product((-1, 1), repeat=3)))


def durations(mask, dt):
    change = np.diff(np.r_[False, mask, False].astype(int))
    return (np.flatnonzero(change == -1) - np.flatnonzero(change == 1)) * dt


def describe(q, qd, h, dt, targets=None, forces=None):
    result = {}
    for f, side in enumerate(('left', 'right')):
        j = model.joint(f'{side}_knee_joint').id
        knee = q[:, model.jnt_qposadr[j]]
        speed = np.abs(qd[:, model.jnt_dofadr[j]])
        # Same geometric definition for references and live state.
        toe = (h[:, f, 0] < .012) & (h[:, f, 1] - h[:, f, 0] > .025)
        slow = speed < .3
        runs = durations(toe, dt)
        pauses = durations(toe & slow, dt)
        r = dict(toe_fraction=float(toe.mean()),
                 sole_clearance_p50_p95_max_m=np.percentile(h[:, f, 2], [50, 95, 100]).tolist(),
                 swing_above_2cm_fraction=float((h[:, f, 2] > .02).mean()),
                 knee_range_rad=np.percentile(knee, [5, 95]).tolist(),
                 toe_knee_abs_speed_median=float(np.median(speed[toe])) if toe.any() else None,
                 toe_duration_p50_p95_max_s=np.percentile(runs, [50, 95, 100]).tolist() if len(runs) else [],
                 toe_and_slow_fraction=float((toe & slow).mean()),
                 toe_and_slow_episodes_over_100ms=int((pauses >= .1).sum()),
                 toe_and_slow_longest_s=float(pauses.max()) if len(pauses) else 0.)
        if forces is not None:
            loaded = (forces[:, f, 0] > 10) & (forces[:, f, 1] < 10)
            r['toe_only_loaded_fraction'] = float(loaded.mean())
            r['slow_knee_during_toe_loaded_fraction'] = float((loaded & slow).mean())
        if targets is not None:
            target = targets[:, names.index(f'{side}_knee_joint')]
            target_speed = np.abs(np.gradient(target, dt))
            r['target_knee_abs_speed_during_toe_median'] = float(np.median(target_speed[toe])) if toe.any() else None
            r['target_actual_knee_error_rms_rad'] = float(np.sqrt(np.mean((target-knee)**2)))
            r['target_and_actual_slow_during_toe_fraction'] = float((toe & slow & (target_speed < .3)).mean())
        result[side] = r
    return result


summary = {'live': {}, 'references': {}, 'definitions': {
    'toe_geometry': 'toe<12mm and heel-toe>25mm', 'slow_knee': 'abs(qd)<0.3rad/s',
    'loaded_toe_only': 'toe normal force>10N, heel normal force<10N',
    'reference_height': 'one constant offset per clip, second percentile sole minimum aligned to 0'}}
for label, lo, hi in (('backward_0.3', 25, 49), ('backward_0.5', 55, 79), ('forward_0.3', 85, 109)):
    idx = np.flatnonzero((d['wall_time'] >= lo) & (d['wall_time'] < hi))
    # Resample by simulated time at the training control interval (20ms).
    t = d['sim_time'][idx]
    sample_t = np.arange(t[0], t[-1], .02)
    ii = idx[np.searchsorted(t, sample_t)]
    q, qd = d['qpos'][ii], d['qvel'][ii]
    if np.mean(q[:,2] < .4) > .05:
        raise RuntimeError(f'{label}: robot fallen; invalid walking capture')
    h, target, force = d['foot_heights'][ii], d['target'][ii], d['foot_force'][ii]
    r = describe(q, qd, h, .02, target, force)
    r['simulated_seconds_per_wall_second'] = float((t[-1]-t[0])/(d['wall_time'][idx[-1]]-d['wall_time'][idx[0]]))
    r['root_height_p05_p50'] = np.percentile(q[:, 2], [5, 50]).tolist()
    summary['live'][label] = r
    fig, axs = plt.subplots(5, 2, figsize=(15, 12), sharex=True)
    tt = sample_t-sample_t[0]
    for f, side in enumerate(('left', 'right')):
        toe = (h[:, f, 0] < .012) & (h[:, f, 1]-h[:, f, 0] > .025)
        for row, joint in enumerate(('hip_pitch', 'knee', 'ankle_pitch')):
            name=f'{side}_{joint}_joint';j=model.joint(name).id
            ax=axs[row, f];ax.plot(tt,q[:,model.jnt_qposadr[j]],label='actual')
            if name in names: ax.plot(tt,target[:,names.index(name)],label='target',alpha=.7)
            ax.fill_between(tt,0,1,where=toe,transform=ax.get_xaxis_transform(),alpha=.12,color='red')
            ax.set_title(name);ax.set_ylabel('rad');ax.legend(loc='upper right')
        axs[3,f].plot(tt,h[:,f,0]*1000,label='toe');axs[3,f].plot(tt,h[:,f,1]*1000,label='heel')
        axs[3,f].set_ylabel('height mm');axs[3,f].legend()
        axs[4,f].plot(tt,force[:,f,0],label='toe');axs[4,f].plot(tt,force[:,f,1],label='heel')
        axs[4,f].set_ylabel('normal force N');axs[4,f].set_xlabel('simulated time s');axs[4,f].legend()
        for ax in axs[:,f]: ax.set_xlim(2,8);ax.grid(alpha=.3)
    fig.suptitle(f'Raw 30000 policy: {label}; shaded = geometric toe support')
    fig.tight_layout();fig.savefig(args.capture/f'{label}.png');plt.close(fig)

for path in sorted(Path('data/ball45_mujoco_limited_ramped_20261019').glob('*backward*.npz')):
    ref=np.load(path);data=mujoco.MjData(model);qs=[];hs=[];fps=float(ref['fps'])
    for i in range(len(ref['joint_pos'])):
        data.qpos[:]=model.qpos0;data.qpos[:3]=ref['body_pos_w'][i,0]
        quat=ref['body_quat_w'][i,0]
        data.qpos[3:7]=quat if str(ref['quaternion_order'].item())=='wxyz' else quat[[3,0,1,2]]
        for k,name in enumerate(ref['joint_names']):
            lo,hi=ref['joint_pos_offsets'][k:k+2];v=ref['joint_pos'][i,lo:hi]
            if hi-lo==4 and str(ref['quaternion_order'].item())=='xyzw': v=v[[3,0,1,2]]
            adr=model.jnt_qposadr[model.joint(str(name)).id];data.qpos[adr:adr+hi-lo]=v
        mujoco.mj_kinematics(model,data);height=[]
        for side in ('left','right'):
            gid=model.geom(f'{side}_ankle_roll_link_collision_1').id
            v=data.geom_xpos[gid]+(corners*model.geom_size[gid])@data.geom_xmat[gid].reshape(3,3).T
            height.append([v[corners[:,0]==1,2].min(),v[corners[:,0]==-1,2].min(),v[:,2].min()])
        qs.append(data.qpos.copy());hs.append(height)
    qs=np.array(qs);hs=np.array(hs);offset=float(np.percentile(hs[:,:,2].min(axis=1),2));hs-=offset
    qd=np.zeros((len(qs),model.nv))
    for i in range(1,len(qs)): mujoco.mj_differentiatePos(model,qd[i],1/fps,qs[i-1],qs[i])
    summary['references'][path.name]=describe(qs,qd,hs,1/fps)
    summary['references'][path.name]['floor_offset_m']=offset
    np.savez_compressed(args.capture/(path.stem+'_kinematic.npz'),qpos=qs,qvel=qd,foot_heights=hs)
(args.capture/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
