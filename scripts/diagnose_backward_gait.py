"""Bounded official-play rollout with fixed commands and foot/limit telemetry."""
import os
import json
from pathlib import Path
from importlib.metadata import entry_points
import numpy as np
import torch
from parallel_asset.newton_runtime import initialize_newton_runtime
initialize_newton_runtime()
for package in entry_points(group="isaaclab.tasks"):
    package.load()
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.entrypoints.backends import play_rsl_rl
from parallel_asset.joints import MOTOR_CONTROL_JOINT_NAMES, AMP_JOINT_NAMES
from parallel_training.tasks.amp.mdp.parallel_interface import _joint_tensor
from parallel_training.tasks.amp.mdp.reference_state import _quat_xyzw_to_matrix

OnPolicyRunner.export_policy_to_jit = lambda *args, **kwargs: None
OnPolicyRunner.export_policy_to_onnx = lambda *args, **kwargs: None
original_get_policy = OnPolicyRunner.get_inference_policy


def get_diagnostic_policy(self, device=None):
    policy = original_get_policy(self, device)
    mode = os.environ.get("PARALLEL_GAIT_MIRROR_MODE", "original")
    if mode == "original":
        return policy
    names = list(MOTOR_CONTROL_JOINT_NAMES)
    permutation = [names.index(n.replace("left_", "right_", 1) if n.startswith("left_")
                               else n.replace("right_", "left_", 1)) for n in names]
    signs = [-1 if "hip_roll" in n or "hip_yaw" in n else 1 for n in names]
    action_indices = torch.tensor(permutation, device=device)
    action_signs = torch.tensor(signs, device=device)
    obs_indices = torch.tensor(list(range(9)) + [9 + i for i in permutation]
                               + [21 + i for i in permutation] + [33 + i for i in permutation], device=device)
    obs_signs = torch.tensor([-1, 1, -1, 1, -1, 1, 1, -1, -1] + signs * 3, device=device)
    assert torch.equal(obs_indices[obs_indices], torch.arange(45, device=device))
    assert torch.equal(obs_signs * obs_signs[obs_indices], torch.ones(45, device=device))

    class MirrorPolicy:
        def __call__(self, observations):
            mirrored = observations.clone()
            mirrored["policy"] = observations["policy"][:, obs_indices] * obs_signs
            output = policy(mirrored)[:, action_indices] * action_signs
            if mode == "backward":
                original = policy(observations)
                command = observations["policy"][:, 6:9]
                factors = torch.stack(((-command[:, 0] - .05) / .1,
                                       (.1 - command[:, 1].abs()) / .08,
                                       (.2 - command[:, 2].abs()) / .15), dim=-1).clamp(0, 1)
                factors = factors.square() * (3 - 2 * factors)
                alpha = factors.prod(dim=-1, keepdim=True)
                return original + .5 * alpha * (output - original)
            return (policy(observations) + output) * .5 if mode == "average" else output

        def reset(self, dones):
            policy.reset(dones)

    print(f"[Gait diagnostic] policy mode={mode}", flush=True)
    return MirrorPolicy()


OnPolicyRunner.get_inference_policy = get_diagnostic_policy


def diagnostic_rollout(step, **kwargs):
    closure = dict(zip(step.__code__.co_freevars, [x.cell_contents for x in step.__closure__]))
    env = closure["env"].unwrapped
    asset = env.scene["robot"]
    body_ids = asset.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True, as_proxy=True)[0].torch
    joint_ids = asset.find_joints(list(AMP_JOINT_NAMES), preserve_order=True, as_proxy=True)[0].torch
    term = env.command_manager._terms["base_velocity"]
    rows = []
    with torch.inference_mode():
        commands = json.loads(os.environ.get("PARALLEL_GAIT_COMMANDS", "[[-0.3,0,0],[-0.5,0,0],[0.3,0,0]]"))
        phase_steps = int(os.environ.get("PARALLEL_GAIT_PHASE_STEPS", "800"))
        for phase, command in enumerate(commands):
            speed = command[0]
            for index in range(phase_steps):
                term.time_left.fill_(1e6)
                term.is_standing_env.fill_(False)
                env.command_manager.get_command("base_velocity")[:] = torch.tensor(command, device=env.device)
                step()
                rotation = _quat_xyzw_to_matrix(asset.data.body_quat_w.torch[:, body_ids])
                position = asset.data.body_pos_w.torch[:, body_ids]
                toe = position + torch.einsum("nbij,j->nbi", rotation, torch.tensor([.099913, 0, -.045], device=env.device))
                heel = position + torch.einsum("nbij,j->nbi", rotation, torch.tensor([-.080087, 0, -.045], device=env.device))
                row = {"speed": torch.full((env.num_envs,), speed, device=env.device),
                       "command": torch.tensor(command, device=env.device).expand(env.num_envs, -1),
                       "phase": torch.full((env.num_envs,), phase, device=env.device),
                       "phase_step": torch.full((env.num_envs,), index, device=env.device),
                       "toe_z": toe[:, :, 2], "heel_z": heel[:, :, 2],
                       "q": _joint_tensor(asset, AMP_JOINT_NAMES, "joint_pos"),
                       "qd": _joint_tensor(asset, AMP_JOINT_NAMES, "joint_vel"),
                       "root_height": asset.data.root_pos_w.torch[:, 2],
                       "root_v": asset.data.root_link_lin_vel_b.torch,
                       "root_w": asset.data.root_ang_vel_b.torch,
                       "terminated": env.reset_terminated.clone(),
                       "timeout": env.reset_time_outs.clone(),
                       "motor_q": _joint_tensor(asset, MOTOR_CONTROL_JOINT_NAMES, "joint_pos"),
                       "target": (env.action_manager._terms["motor_position"].processed_actions
                                  + env.action_manager._terms["motor_position"]._motor_zero_offsets).clone()}
                rows.append({k: v.detach().cpu().numpy().copy() for k, v in row.items()})
                if index % 200 == 0:
                    print(f"[Gait diagnostic] command={command} step={index}/{phase_steps}", flush=True)
    output = Path(os.environ["PARALLEL_GAIT_DIAGNOSTIC_OUTPUT"])
    fields = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    fields.update(joint_names=np.asarray(AMP_JOINT_NAMES), motor_names=np.asarray(MOTOR_CONTROL_JOINT_NAMES),
                  soft_limits=asset.data.soft_joint_pos_limits.torch[:, joint_ids].cpu().numpy(),
                  mirror_mode=os.environ.get("PARALLEL_GAIT_MIRROR_MODE", "original"))
    np.savez_compressed(output, **fields)
    print(f"[Gait diagnostic] saved {output}", flush=True)


play_rsl_rl.run_playback = diagnostic_rollout
from parallel_training.scripts.play import main
main()
