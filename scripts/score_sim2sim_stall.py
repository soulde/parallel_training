"""Replay captured states through training reward formulas and frozen AMP discriminator."""
import argparse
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
parser.add_argument('--runtime',type=Path,required=True)
parser.add_argument('--run',type=Path,required=True)
args=parser.parse_args()
torch.set_num_threads(1)
d=np.load(args.capture/'live.npz')
cfg=yaml.unsafe_load((args.run/'params/agent.yaml').read_text())
ecfg=yaml.unsafe_load((args.run/'params/env.yaml').read_text())
alg=cfg['algorithm'];reward=ecfg['rewards']
model=XmlHardwareAdapter(args.runtime/'model.xml',floating_base=True,root_body='pelvis',initial_root_height=.82,ground_plane=True).build_model()
md=mujoco.MjData(model)
amp_names=alg['joint_names'];amp_ids=[model.joint(n).id for n in amp_names]
limit_names=reward['joint_pos_limits']['params']['asset_cfg']['joint_names']
limit_ids=[model.joint(n).id for n in limit_names]
factor=float(ecfg['scene']['robot']['soft_joint_pos_limit_factor'])
limits=model.jnt_range[limit_ids];center=limits.mean(axis=1);half=(limits[:,1]-limits[:,0])*factor/2
low,high=center-half,center+half
forbidden=set(reward['collision']['params']['sensor_cfg']['body_names'])
states=[];velocity=[];violation=[];contacts=[]
# Each target change identifies a new 50Hz motor command. Score its resulting
# state at the next command boundary; omit warm-up and phase changes.
changed=np.r_[True,np.any(np.abs(np.diff(d['target'],axis=0))>1e-10,axis=1)]
idx=np.flatnonzero(changed & (d['wall_time']>37) & (d['wall_time']<44))
idx=idx[np.isfinite(d['target'][idx]).all(axis=1)]
for i in idx:
    md.qpos[:]=d['qpos'][i];md.qvel[:]=d['qvel'][i];md.ctrl[:]=d['ctrl'][i]
    mujoco.mj_forward(model,md)
    root=model.body('pelvis').id;R=md.xmat[root].reshape(3,3);origin=md.xpos[root]
    v=np.zeros(6);mujoco.mj_objectVelocity(model,md,mujoco.mjtObj.mjOBJ_XBODY,root,v,1)
    # XBODY measures link origin rather than inertial COM.
    np.testing.assert_allclose(v[3:],R.T@md.qvel[:3],atol=1e-6)
    points=[]
    for marker in ('left_toe','right_toe'):
        site=model.site(marker).id;points.extend(R.T@(md.site_xpos[site]-origin))
    for n in alg['key_body_names']:
        points.extend(R.T@(md.xpos[model.body(n).id]-origin))
    q=md.qpos[model.jnt_qposadr[amp_ids]];qd=md.qvel[model.jnt_dofadr[amp_ids]]
    states.append(np.r_[v[3:],v[:3],q,qd,points]);velocity.append(np.r_[v[3:],v[:3]])
    pos=md.qpos[model.jnt_qposadr[limit_ids]]
    violation.append(np.maximum(low-pos,0).sum()+np.maximum(pos-high,0).sum())
    hit=set()
    for c in md.contact[:md.ncon]:
        for g in (c.geom1,c.geom2):
            n=model.body(int(model.geom_bodyid[g])).name
            if n in forbidden: hit.add(n)
    contacts.append(len(hit))
states=np.asarray(states,dtype=np.float32);velocity=np.asarray(velocity)
checkpoint=torch.load(args.run/'model_29999.pt',map_location='cpu',weights_only=False)
disc=MLP(2*states.shape[1],1,alg['discriminator_hidden_dims'],alg['discriminator_activation']).eval()
disc.load_state_dict(checkpoint['amp_discriminator_state_dict'])
normalizer=AmpNormalizer(states.shape[1]).eval();normalizer.load_state_dict(checkpoint['amp_normalizer_state_dict'])
with torch.no_grad():
    x=normalizer(torch.from_numpy(states));score=disc(torch.cat((x[:-1],x[1:]),dim=1)).squeeze(1)
    style=compute_amp_reward(score).numpy()
idx=idx[1:];t=d['wall_time'][idx];v=velocity[1:]
target=d['target'][idx];action_delta=np.diff(d['target'][np.r_[idx[0]-1,idx]],axis=0)/.5
# Replace the first difference with the actual preceding command boundary.
all_idx=np.flatnonzero(changed & np.isfinite(d['target']).all(axis=1))
prev=all_idx[np.searchsorted(all_idx,idx)-1]
action_delta=(d['target'][idx]-d['target'][prev])/.5
terms={}
error=v[:,:2]-np.array([-.3,0.])
terms['linear_tracking']=4*np.exp(-np.sum((error*np.array([1.,1.4]))**2,axis=1)/.125)
terms['yaw_tracking']=2*np.exp(-v[:,5]**2/.0625)
terms['linear_rms']=-.2*np.sqrt(np.mean(error**2,axis=1)+1e-8)
terms['yaw_rms']=-.1*np.sqrt(v[:,5]**2+1e-8)
terms['action_rate']=float(reward['action_rate']['weight'])*np.sum(action_delta**2,axis=1)
terms['joint_limits']=-10*np.array(violation[1:])
assert max(contacts)==0,'Contact history would need explicit replay for nonzero collision term'
terms['collision']=np.zeros(len(t));terms['termination']=np.zeros(len(t))
task_scale=float(alg['task_reward_scale']);amp_scale=float(alg['style_reward_scale'])
# Task manager multiplies weighted terms by dt; AMP contribution does not.
contrib={k:val*.02*task_scale for k,val in terms.items()}
contrib['amp']=amp_scale*style
contrib['total']=sum(contrib.values())
phases={'enter_plateau':(40.65,40.915),'plateau':(40.915,41.175),'leave_plateau':(41.175,41.50)}
summary={'checkpoint':str(args.run/'model_29999.pt'),'feature_dim':states.shape[1],
 'reward_units':'mean combined reward per control step; task*.02*.65, AMP*.06',
 'limitations':['Offline reconstruction of sim2sim states, not a Newton training rollout or causal intervention.',
                'Action-rate reconstructed at motor command arrival boundaries; contact histories not stored, but no forbidden-body contacts found.',
                'Uses final frozen discriminator; training-time discriminator changed over learning.'],
 'phases':{}}
for name,(lo,hi) in phases.items():
    s=(t>=lo)&(t<hi)
    summary['phases'][name]={'samples':int(s.sum()),'velocity_body_mean':v[s].mean(axis=0).tolist(),
        'discriminator_mean':float(score.numpy()[s].mean()),'style_unscaled_mean':float(style[s].mean()),
        'contributions':{k:float(val[s].mean()) for k,val in contrib.items()}}
np.savez_compressed(args.capture/'reward_trace.npz',time=t,velocity=v,amp_state=states[1:],
                    discriminator=score.numpy(),**contrib)
(args.capture/'reward_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,ax=plt.subplots(4,1,figsize=(12,10),sharex=True)
j=model.joint('right_knee_joint').id
ax[0].plot(t,np.rad2deg(d['qpos'][idx,model.jnt_qposadr[j]]),label='actual knee')
ax[0].plot(t,np.rad2deg(target[:,d['motor_names'][0].tolist().index('right_knee_joint')]),label='target knee');ax[0].set_ylabel('deg')
ax[1].plot(t,v[:,0],label='body vx');ax[1].axhline(-.3,ls='--',color='gray');ax[1].set_ylabel('m/s')
for k in ('linear_tracking','yaw_tracking','amp','joint_limits'): ax[2].plot(t,contrib[k],label=k)
ax[2].plot(t,contrib['total'],label='total',color='black');ax[2].set_ylabel('reward / step')
for k in ('linear_rms','yaw_rms','action_rate'): ax[3].plot(t,contrib[k],label=k)
ax[3].set_ylabel('reward / step');ax[3].set_xlabel('capture wall time (s)')
for a in ax:
    a.axvspan(40.915,41.175,color='red',alpha=.12);a.grid(alpha=.3);a.legend(loc='best');a.set_xlim(40.2,41.8)
fig.tight_layout();fig.savefig(args.capture/'reward_trace.png',dpi=150)
print(json.dumps(summary,indent=2))
