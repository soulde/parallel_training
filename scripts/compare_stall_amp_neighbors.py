"""Compare a captured pause against the exact normalized expert AMP features."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from rsl_rl.datasets.variable_dof_motion_dataset import VariableDofMotionDataset
from rsl_rl.algorithms.amp import AmpNormalizer, compute_amp_reward
from rsl_rl.modules import MLP

parser=argparse.ArgumentParser()
parser.add_argument('capture',type=Path)
parser.add_argument('--run',type=Path,required=True)
args=parser.parse_args()
torch.set_num_threads(1)
cfg=yaml.unsafe_load((args.run/'params/agent.yaml').read_text())['algorithm']
motion_dir=Path('data/ball45_mujoco_limited_ramped_20261019')
files=sorted(motion_dir.glob('amp_*.npz'))
dataset=VariableDofMotionDataset(str(motion_dir),device='cpu',amp_observation_dim=42,
    joint_names=cfg['joint_names'],rsi_joint_names=cfg['rsi_joint_names'],
    key_body_names=cfg['key_body_names'],marker_body_points=cfg['marker_body_points'],
    amp_coordinate_frame=cfg['amp_coordinate_frame'],motion_file_pattern='amp_.*[.]npz')
checkpoint=torch.load(args.run/'model_29999.pt',map_location='cpu',weights_only=False)
normalizer=AmpNormalizer(42).eval();normalizer.load_state_dict(checkpoint['amp_normalizer_state_dict'])
disc=MLP(84,1,cfg['discriminator_hidden_dims'],cfg['discriminator_activation']).eval()
disc.load_state_dict(checkpoint['amp_discriminator_state_dict'])
live=np.load(args.capture/'reward_trace.npz')
live_states=torch.from_numpy(live['amp_state']).float()
live_norm=normalizer(live_states)
expert_states=[dataset._all_observations(m).float() for m in dataset.motions]
expert_norm=[normalizer(x) for x in expert_states]
expert_pairs=torch.cat([torch.cat((x[:-1],x[1:]),dim=1) for x in expert_norm])
meta=dataset.frame_indices
expert_ids=torch.tensor([m for m,f in meta])
pairs=torch.cat((live_norm[:-1],live_norm[1:]),dim=1)
times=live['time'][1:]
selected=np.flatnonzero((times>=40.915)&(times<41.175))
query=pairs[selected]
groups={'root_velocity':list(range(6)), 'joint_position':list(range(6,18)),
        'joint_velocity':list(range(18,30)), 'toe_position':list(range(30,36)),
        'ankle_position':list(range(36,42))}


def scores(x):
    with torch.no_grad():
        logits=disc(x).squeeze(-1)
        return logits.numpy(),compute_amp_reward(logits).numpy()


def nearest(query, pool):
    dist=torch.cdist(query,pool)/np.sqrt(query.shape[1])
    return dist.min(dim=1)


def metadata(index):
    motion,frame=meta[index]
    return {'clip':files[motion].name,'frame':frame,'seconds':frame/float(dataset.motions[motion]['fps'])}


distance,indices=nearest(query,expert_pairs)
qlogit,qstyle=scores(query);elogit,estyle=scores(expert_pairs)
record=[]
for i,k in enumerate(indices.tolist()):
    neighbor=expert_pairs[k];difference=(query[i]-neighbor).reshape(2,42)
    r={'time':float(times[selected[i]]),'normalized_rms_distance':float(distance[i]),
       'live_style':float(qstyle[i]),'neighbor_style':float(estyle[k]),**metadata(k),
       'group_rms':{name:float(difference[:,ids].square().mean().sqrt()) for name,ids in groups.items()}}
    record.append(r)

# Context for a nearest pair: compare how BOTH trajectories continue over the
# same 0.26s. This checks similarity of behavior rather than one posture only.
closest=int(distance.argmin());nearest_index=int(indices[closest]);motion,frame=meta[nearest_index]
mean_query=query.mean(dim=0,keepdim=True)
_,mean_idx=nearest(mean_query,expert_pairs)
canonical_idx=int(mean_idx[0]);cm,cf=meta[canonical_idx]
query_start=int(selected[0]);window=live_norm[query_start:query_start+len(selected)+1]
length=window.shape[0]
windows=[];window_meta=[]
for mi,x in enumerate(expert_norm):
    for fi in range(len(x)-length+1):
        windows.append(x[fi:fi+length].flatten());window_meta.append((mi,fi))
windows=torch.stack(windows)
wd,wi=nearest(window.flatten()[None],windows);wm,wf=window_meta[int(wi[0])]

# Reference scale: leave-one-clip-out nearest distances for expert queries.
# Adjacent frames in the same clip cannot make this baseline trivially zero.
rng=np.random.default_rng(42)
sample=rng.choice(len(expert_pairs),size=min(512,len(expert_pairs)),replace=False)
baseline=[]
for batch in np.array_split(sample,8):
    dist=torch.cdist(expert_pairs[batch],expert_pairs)/np.sqrt(84)
    dist.masked_fill_(expert_ids[batch,None]==expert_ids[None,:],float('inf'))
    baseline.extend(dist.min(dim=1).values.tolist())
baseline=np.array(baseline)

# Local group substitutions are sensitivity probes, not causal attribution:
# mixed feature vectors need not correspond to a physically valid robot.
substitutions={}
neighbors=expert_pairs[indices]
for name,ids in groups.items():
    hybrid=query.clone();columns=ids+[x+42 for x in ids]
    hybrid[:,columns]=neighbors[:,columns]
    _,style=scores(hybrid)
    substitutions[name]={'style_after_replacing_with_nearest_expert':float(style.mean()),
                         'delta_from_live':float(style.mean()-qstyle.mean())}

knee=6+cfg['joint_names'].index('right_knee_joint')
summary={'metric':'RMS distance after shared checkpoint normalizer and clamp[-10,10]; 2-frame84D',
    'expert_clips':len(files),'expert_transitions':len(expert_pairs),
    'live_pause_mean_style':float(qstyle.mean()),
    'expert_style_p05_p50_p95':np.percentile(estyle,[5,50,95]).tolist(),
    'nearest_pair_distance_p05_p50_p95':np.percentile(distance.numpy(),[5,50,95]).tolist(),
    'expert_leave_clip_out_distance_p05_p50_p95':np.percentile(baseline,[5,50,95]).tolist(),
    'pause_distance_percentiles_among_expert_baseline':[float((baseline<x).mean()) for x in distance.tolist()],
    'neighbor_clip_counts':dict(Counter(r['clip'] for r in record)), 'neighbors':record,
    'mean_pause_nearest':metadata(canonical_idx),
    'long_window':{'frames':length,'duration_s':(length-1)*.02,'distance':float(wd[0]),
                   'clip':files[wm].name,'start_frame':wf,
                   'live_right_knee_angle_range_deg':np.rad2deg(live_states[query_start:query_start+length,knee].numpy()).tolist(),
                   'expert_right_knee_angle_range_deg':np.rad2deg(expert_states[wm][wf:wf+length,knee].numpy()).tolist()},
    'group_substitution_sensitivity':substitutions,
    'limitations':['Nearest distance is not the discriminator decision rule.',
        'Group substitution creates potentially unphysical hybrid inputs and is only a sensitivity check.',
        'Long-window distance has no independent calibrated threshold; inspect aligned trajectories.']}
(args.capture/'amp_neighbor_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
np.savez_compressed(args.capture/'amp_neighbors.npz',query=query.numpy(),nearest=neighbors.numpy(),
                     distances=distance.numpy(),expert_baseline=baseline,
                     expert_logits=elogit,expert_style=estyle)

fig,ax=plt.subplots(3,2,figsize=(14,10))
representative=closest
live_center=query_start+representative+1
lt=live['time']-live['time'][live_center]
ext=(np.arange(len(expert_states[motion]))-frame)*.02
ax[0,0].plot(lt,np.rad2deg(live_states[:,knee]),label='live right knee')
ax[0,1].plot(ext,np.rad2deg(expert_states[motion][:,knee]),label='nearest pair expert right knee')
ax[1,0].plot(lt,live_states[:,knee+12],label='live right knee velocity')
ax[1,1].plot(ext,expert_states[motion][:,knee+12],label='nearest pair expert knee velocity')
for col in (0,1):
    ax[0,col].set_ylim(-10,80);ax[1,col].set_ylim(-10,10)
    for a in ax[:2,col]: a.set_xlim(-.5,.5);a.axvline(0,color='gray',ls='--');a.legend();a.grid(alpha=.3)
ax[0,0].set_title('Live pause context');ax[0,1].set_title(f'{files[motion].stem}, frame {frame}')
ax[2,0].hist(baseline,bins=40,alpha=.6,label='expert nearest other clip')
for value in distance.tolist(): ax[2,0].axvline(value,color='red',alpha=.3)
ax[2,0].set_xlabel('normalized RMS distance');ax[2,0].legend()
ax[2,1].hist(estyle,bins=40,alpha=.6,label='all expert style scores')
ax[2,1].axvline(float(qstyle.mean()),color='red',label='live pause mean');ax[2,1].legend()
fig.tight_layout();fig.savefig(args.capture/'amp_neighbors.png',dpi=150)
print(json.dumps({k:v for k,v in summary.items() if k!='neighbors'},indent=2))
