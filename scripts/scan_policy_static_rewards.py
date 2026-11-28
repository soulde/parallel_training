"""Score current policy captures; detect pauses without using expert data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
import yaml
from rsl_rl.modules import MLP
from rsl_rl.algorithms.amp import AmpNormalizer, compute_amp_reward
from robot_learning_lab_sim_infer.xml_adapter import XmlHardwareAdapter

parser=argparse.ArgumentParser()
parser.add_argument('capture',type=Path)
args=parser.parse_args()
source=json.loads((args.capture/'source.json').read_text())
runtime=Path(source['runtime']);checkpoint=Path(source['checkpoint']);run=checkpoint.parent
agent=yaml.unsafe_load((run/'params/agent.yaml').read_text());env=yaml.unsafe_load((run/'params/env.yaml').read_text())
alg=agent['algorithm'];rewards=env['rewards'];torch.set_num_threads(1)
with np.load(args.capture/'live.npz') as archive:
    d={name:archive[name] for name in archive.files}
names=d['motor_names'][0].tolist()
model=XmlHardwareAdapter(runtime/'model.xml',floating_base=True,root_body='pelvis',initial_root_height=.82,ground_plane=True).build_model()
assert model.nq==d['qpos'].shape[1]
md=mujoco.MjData(model);root=model.body('pelvis').id
amp_ids=[model.joint(n).id for n in alg['joint_names']]
motor_ids=[model.joint(n).id for n in names]
limit_ids=[model.joint(n).id for n in rewards['joint_pos_limits']['params']['asset_cfg']['joint_names']]
limits=model.jnt_range[limit_ids];center=limits.mean(axis=1)
half=(limits[:,1]-limits[:,0])*float(env['scene']['robot']['soft_joint_pos_limit_factor'])/2
low,high=center-half,center+half
forbidden=set(rewards['collision']['params']['sensor_cfg']['body_names'])
changed=np.r_[True,np.any(np.abs(np.diff(d['target'],axis=0))>1e-10,axis=1)]
all_indices=np.flatnonzero(changed & np.isfinite(d['target']).all(axis=1))
idx=all_indices[(d['wall_time'][all_indices]>24)&(d['wall_time'][all_indices]<110)]
states=[];velocities=[];violations=[];bad_contacts=[];upright=[]
for count,i in enumerate(idx):
    md.qpos[:]=d['qpos'][i];md.qvel[:]=d['qvel'][i];md.ctrl[:]=d['ctrl'][i]
    # Reward features need poses, velocities and collision pairs, not a new
    # constrained dynamics solve at every captured state.
    mujoco.mj_kinematics(model,md)
    mujoco.mj_comPos(model,md)
    mujoco.mj_comVel(model,md)
    mujoco.mj_collision(model,md)
    R=md.xmat[root].reshape(3,3);origin=md.xpos[root];v=np.zeros(6)
    mujoco.mj_objectVelocity(model,md,mujoco.mjtObj.mjOBJ_XBODY,root,v,1)
    if count in (0,1000):
        mujoco.mj_forward(model,md)
        full_velocity=np.zeros(6)
        mujoco.mj_objectVelocity(model,md,mujoco.mjtObj.mjOBJ_XBODY,root,full_velocity,1)
        np.testing.assert_allclose(v,full_velocity,atol=1e-8)
    np.testing.assert_allclose(v[3:],R.T@md.qvel[:3],atol=1e-6)
    points=[]
    for n in ('left_toe','right_toe'):points.extend(R.T@(md.site_xpos[model.site(n).id]-origin))
    for n in alg['key_body_names']:points.extend(R.T@(md.xpos[model.body(n).id]-origin))
    states.append(np.r_[v[3:],v[:3],md.qpos[model.jnt_qposadr[amp_ids]],md.qvel[model.jnt_dofadr[amp_ids]],points])
    velocities.append(np.r_[v[3:],v[:3]])
    pos=md.qpos[model.jnt_qposadr[limit_ids]]
    violations.append(np.maximum(low-pos,0).sum()+np.maximum(pos-high,0).sum())
    hit=set()
    for c in md.contact[:md.ncon]:
        for gid in (c.geom1,c.geom2):
            n=model.body(int(model.geom_bodyid[gid])).name
            if n in forbidden:hit.add(n)
    bad_contacts.append(len(hit));upright.append(md.qpos[2]>.4 and R[2,2]>.7)
np.savez_compressed(args.capture/'reward_feature_cache.npz',indices=idx,
    states=np.asarray(states),velocities=np.asarray(velocities),violations=violations,
    bad_contacts=bad_contacts,upright=upright)
states=torch.tensor(np.asarray(states),dtype=torch.float32)
ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
norm=AmpNormalizer(42).eval();norm.load_state_dict(ckpt['amp_normalizer_state_dict'])
disc=MLP(84,1,alg['discriminator_hidden_dims'],alg['discriminator_activation']).eval();disc.load_state_dict(ckpt['amp_discriminator_state_dict'])
with torch.no_grad():
    z=norm(states);logits=disc(torch.cat((z[:-1],z[1:]),dim=1)).squeeze(1)
    style=compute_amp_reward(logits).numpy()
step_dt=np.diff(d['sim_time'][idx]);idx=idx[1:];t=d['wall_time'][idx];v=np.asarray(velocities)[1:]
phase=np.full(len(t),-1)
for k,(lo,hi) in enumerate(((25,49),(55,79),(85,109))):phase[(t>=lo)&(t<hi)]=k
valid=(phase>=0)&np.asarray(upright)[1:]&(step_dt<.04)&(step_dt>.005)
for k in range(3):
    if (valid&(phase==k)).sum()<1000:raise RuntimeError(f'phase{k}: too few upright control samples')
command=np.zeros((len(t),3));command[:,0]=np.where(t<50,-.3,np.where(t<80,-.5,.3))
error=v[:,:2]-command[:,:2]
prev=all_indices[np.searchsorted(all_indices,idx)-1]
delta=(d['target'][idx]-d['target'][prev])/.5
terms={
 'linear_tracking':4*np.exp(-np.sum((error*[1,1.4])**2,axis=1)/.125),
 'yaw_tracking':2*np.exp(-v[:,5]**2/.0625),
 'linear_rms':-.2*np.sqrt(np.mean(error**2,axis=1)+1e-8),
 'yaw_rms':-.1*np.sqrt(v[:,5]**2+1e-8),
 'action_rate':float(rewards['action_rate']['weight'])*np.sum(delta**2,axis=1),
 'joint_limits':-10*np.array(violations[1:])}
if np.asarray(bad_contacts)[1:][valid].max()!=0:
    raise RuntimeError('Forbidden-body contacts present; force-history replay needed to score collision accurately')
terms['collision']=np.zeros(len(t));terms['termination']=np.zeros(len(t))
contribution={k:x*.02*float(alg['task_reward_scale']) for k,x in terms.items()}
contribution['amp']=float(alg['style_reward_scale'])*style
contribution['total']=sum(contribution.values())


def persistent(mask,minimum=.1):
    mask=mask&valid
    out=np.zeros(len(mask),bool);events=[]
    # Break event runs at command discontinuities and long sample gaps.
    starts=np.flatnonzero(mask & ~np.r_[False,mask[:-1]& (np.diff(t)<.04)])
    ends=np.flatnonzero(mask & ~np.r_[mask[1:]&(np.diff(t)<.04),False])+1
    for a,b in zip(starts,ends):
        duration=d['sim_time'][idx[b-1]]-d['sim_time'][idx[a]]+.02
        if duration+1e-6>=minimum:
            out[a:b]=True;events.append((int(a),int(b),float(duration)))
    return out,events


pause=np.zeros((len(t),2),bool);event_rows=[]
for side_id,side in enumerate(('left','right')):
    jid=model.joint(f'{side}_knee_joint').id
    knee=d['qpos'][idx,model.jnt_qposadr[jid]];speed=np.abs(d['qvel'][idx,model.jnt_dofadr[jid]])
    pause[:,side_id],events=persistent((knee>.5)&(speed<.3))
    for a,b,duration in events:
        force=d['foot_force'][idx[a:b],side_id]
        row={'side':side,'command_vx':float(command[a,0]),'start_s':float(t[a]),'end_s':float(t[b-1]),
             'duration_s':duration,'knee_deg_mean':float(np.rad2deg(knee[a:b]).mean()),
             'target_knee_deg_change':float(np.rad2deg(d['target'][idx[b-1],names.index(f'{side}_knee_joint')]-d['target'][idx[a],names.index(f'{side}_knee_joint')])) ,
             'toe_only_loaded_fraction':float(((force[:,0]>10)&(force[:,1]<10)).mean()),
             'velocity_x_mean':float(v[a:b,0].mean()),'amp_style_mean':float(style[a:b].mean())}
        row.update({k:float(x[a:b].mean()) for k,x in contribution.items()});event_rows.append(row)
any_pause=pause.any(axis=1)
motor_speed=np.sqrt(np.mean(d['qvel'][idx][:,model.jnt_dofadr[motor_ids]]**2,axis=1))
all_motor_pause,all_events=persistent(motor_speed<.3)
strict_motor_pause,strict_events=persistent(np.max(np.abs(d['qvel'][idx][:,model.jnt_dofadr[motor_ids]]),axis=1)<.3)
body_stop,body_events=persistent(np.linalg.norm(v[:,:2],axis=1)<.05)


def distribution(mask):
    if not mask.any():return {'samples':0}
    return {'samples':int(mask.sum()),'style_p10_p50_p90':np.percentile(style[mask],[10,50,90]).tolist(),
        'style_mean':float(style[mask].mean()),'mean_velocity_x':float(v[mask,0].mean()),
        'contribution_mean':{k:float(x[mask].mean()) for k,x in contribution.items()}}


summary={'checkpoint':str(checkpoint),'action_rate':float(rewards['action_rate']['weight']),
 'definitions':{'knee_pause':'knee>0.5rad AND abs(knee_velocity)<0.3rad/s for >=0.1s',
                'all_motor_pause':'RMS of 12 actual motor velocities <0.3rad/s for >=0.1s',
                'body_stop':'XY body speed<0.05m/s for >=0.1s',
                'reward_units':'mixed reward per control step, task*.02*.65; AMP*.06'},
 'whole_capture':{'valid_control_samples':int(valid.sum()),'all_motor_pause_events':len(all_events),
                  'all_motors_below_0_3_events':len(strict_events),'body_stop_events':len(body_events)},
 'by_command':{},'events':event_rows,
 'limitations':['Offline MuJoCo capture scored using frozen latest discriminator; not original training reward logs.',
                'Only one continuous trial per command. Pause samples are temporally correlated.',
                'No counterfactual causal conclusion from reward distributions alone.']}
for k,label in enumerate(('backward_0.3','backward_0.5','forward_0.3')):
    mask=valid&(phase==k)
    summary['by_command'][label]={'left_pause_fraction':float(pause[mask,0].mean()),'right_pause_fraction':float(pause[mask,1].mean()),
      'pause':distribution(mask&any_pause),'moving':distribution(mask&~any_pause),
      'motor_low_rms':distribution(mask&all_motor_pause),
      'all_motors_below_0_3':distribution(mask&strict_motor_pause),
      'motor_low_rms_events':int(sum(phase[a]==k for a,b,duration in all_events)),
      'motor_low_rms_durations_s':[duration for a,b,duration in all_events if phase[a]==k],
      'event_count_left':int(sum(x['side']=='left' and x['command_vx']==command[mask,0][0] for x in event_rows)),
      'event_count_right':int(sum(x['side']=='right' and x['command_vx']==command[mask,0][0] for x in event_rows))}
(args.capture/'policy_static_reward_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (args.capture/'pause_events.csv').open('w') as stream:
    if event_rows:
        writer=csv.DictWriter(stream,fieldnames=list(event_rows[0]));writer.writeheader();writer.writerows(event_rows)
np.savez_compressed(args.capture/'policy_reward_trace.npz',time=t,valid=valid,phase=phase,style=style,
                    amp_state=states[1:].numpy(),pause=pause,velocity=v,**contribution)
fig,axs=plt.subplots(2,3,figsize=(16,8))
for k,label in enumerate(summary['by_command']):
    mask=valid&(phase==k)
    for paused,color,text in ((False,'steelblue','moving'),(True,'tomato','knee pause')):
        m=mask&(any_pause==paused)
        if m.any():
            axs[0,k].hist(style[m],bins=np.linspace(0,1,41),density=True,alpha=.5,label=f'{text} n={m.sum()}',color=color)
            axs[1,k].hist(contribution['total'][m],bins=np.linspace(-.02,.14,41),density=True,alpha=.5,label=text,color=color)
    axs[0,k].set_title(label);axs[0,k].set_xlabel('AMP style score (0-1)');axs[1,k].set_xlabel('total mixed reward / step')
    for a in axs[:,k]:a.legend();a.set_ylabel('density');a.grid(alpha=.2)
fig.tight_layout();fig.savefig(args.capture/'policy_static_reward_distribution.png',dpi=150)
print(json.dumps({k:v for k,v in summary.items() if k!='events'},indent=2))
