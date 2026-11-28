"""Short CPU counterfactuals using the same setup as score_sim2sim_stall.py."""
import runpy
from pathlib import Path
import json
import numpy as np
import mujoco
import torch
from robot_learning_lab_sim_infer.dds.types import MotorCommand, MotorControlMode
from robot_learning_lab_sim_infer.xml_adapter import XmlHardwareAdapter

g=runpy.run_path(str(Path(__file__).with_name('score_sim2sim_stall.py')),run_name='__main__')
args=g['args'];model=g['model'];d=g['d'];alg=g['alg'];disc=g['disc'];norm=g['normalizer']
deploy=json.loads((args.runtime/'deploy.json').read_text())
policy=torch.jit.load(str(args.runtime/'policy.pt'),map_location='cpu').eval()
names=deploy['joint_order'];motor_ids=[model.joint(n).id for n in names]
source_names=d['motor_names'][0].tolist();permutation=[source_names.index(n) for n in names]
adapter=XmlHardwareAdapter(args.runtime/'model.xml',floating_base=True,root_body='pelvis',initial_root_height=.82,ground_plane=True)
adapter.build_model()
start=int(np.argmin(np.abs(d['wall_time']-41.175)))
initial_target=d['target'][start,permutation].copy()
root=model.body('pelvis').id;right=names.index('right_knee_joint')


def features(md):
    R=md.xmat[root].reshape(3,3);origin=md.xpos[root];v=np.zeros(6)
    mujoco.mj_objectVelocity(model,md,mujoco.mjtObj.mjOBJ_XBODY,root,v,1)
    points=[]
    for n in ('left_toe','right_toe'): points.extend(R.T@(md.site_xpos[model.site(n).id]-origin))
    for n in alg['key_body_names']: points.extend(R.T@(md.xpos[model.body(n).id]-origin))
    ids=g['amp_ids']
    return np.r_[v[3:],v[:3],md.qpos[model.jnt_qposadr[ids]],md.qvel[model.jnt_dofadr[ids]],points].astype(np.float32),v


results={}
for mode in ('policy','hold_right_knee','hold_all','delay_all_260ms'):
    md=mujoco.MjData(model);md.qpos[:]=d['qpos'][start];md.qvel[:]=d['qvel'][start];md.ctrl[:]=d['ctrl'][start]
    mujoco.mj_forward(model,md);previous_feature,_=features(md)
    last=initial_target/.5;total=0.;trace=[]
    for step in range(100):
        v6=np.zeros(6);mujoco.mj_objectVelocity(model,md,mujoco.mjtObj.mjOBJ_XBODY,root,v6,1)
        R=md.xmat[root].reshape(3,3)
        observation=np.r_[v6[:3],R.T@np.array([0.,0.,-1.]),[-.3,0.,0.],
                          md.qpos[model.jnt_qposadr[motor_ids]],md.qvel[model.jnt_dofadr[motor_ids]],last].astype(np.float32)
        with torch.no_grad(): action=policy(torch.from_numpy(observation[None])).numpy()[0].astype(float)
        target=action*.5
        if mode=='hold_right_knee': target[right]=initial_target[right]
        if mode=='hold_all' or (mode=='delay_all_260ms' and step<13): target=initial_target.copy()
        action=target/.5
        command=MotorCommand(timestamp_ns=0,control_mode=MotorControlMode.MIT,joint_names=names,
             position=target.tolist(),velocity=[0.]*12,kp=deploy['actuator']['stiffness'],
             kd=deploy['actuator']['damping'],torque=[0.]*12)
        for _ in range(4):
            adapter.apply_motor_command(model,md,command);mujoco.mj_step(model,md)
        mujoco.mj_forward(model,md)
        feature,v=features(md)
        pair=torch.from_numpy(np.stack([previous_feature,feature]))
        with torch.no_grad():
            normalized=norm(pair);prediction=disc(normalized.flatten()[None]).item()
        amp=.06*max(0.,1.-.25*(prediction-1.)**2)
        error=v[3:5]-np.array([-.3,0.]);task=4*np.exp(-np.sum((error*[1,1.4])**2)/.125)+2*np.exp(-v[2]**2/.0625)
        task-=.2*np.sqrt(np.mean(error**2)+1e-8)+.1*np.sqrt(v[2]**2+1e-8)
        task+=-.0001*np.sum((action-last)**2)
        pos=md.qpos[model.jnt_qposadr[g['limit_ids']]]
        task-=10*(np.maximum(g['low']-pos,0).sum()+np.maximum(pos-g['high'],0).sum())
        illegal=False
        penalized=set()
        for ci,c in enumerate(md.contact[:md.ncon]):
            force=np.zeros(6);mujoco.mj_contactForce(model,md,ci,force)
            bodies={model.body(int(model.geom_bodyid[gid])).name for gid in (c.geom1,c.geom2)}
            if force[0] > 1. and 'pelvis' in bodies:
                illegal=True
            if force[0] > 10.:
                penalized.update(bodies & g['forbidden'])
        task-=10*len(penalized)
        # Approximate training illegal-contact reset. Stop after first contact;
        # do not compare a fallen robot's continuing rewards against walking.
        if illegal: task-=300
        r=.65*.02*task+amp;total+=r
        trace.append({'time':(step+1)*.02,'root_height':float(md.qpos[2]),'vx':float(v[3]),'reward':float(r),'amp':float(amp),'terminated':illegal})
        last=action;previous_feature=feature
        if illegal: break
    results[mode]={'steps':len(trace),'duration_s':len(trace)*.02,'terminated':illegal,
                   'reward_sum_until_termination':total,'final_root_height':trace[-1]['root_height'],
                   'mean_vx':float(np.mean([r['vx'] for r in trace])),'trace':trace}
(args.capture/'counterfactual.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps({k:{n:v for n,v in r.items() if n!='trace'} for k,r in results.items()},indent=2))
