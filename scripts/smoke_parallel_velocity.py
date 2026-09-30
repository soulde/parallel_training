"""Run a minimal policy observation/action smoke test in Isaac Lab EA."""

# Imports below the AppLauncher are intentional: Isaac Lab modules need the Kit app initialized first.
# ruff: noqa: E402, I001

from __future__ import annotations

import argparse

import torch

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="ParallelTraining-Velocity-Parallel")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=3)
parser.add_argument("--check_ankle", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym

import parallel_training.tasks.amp.config.parallel  # noqa: E402,F401
from parallel_training.rl_test_model import build_test_actor  # noqa: E402
from parallel_training.tasks.amp.config.parallel.env_cfg import VelocityEnvCfg  # noqa: E402
from parallel_training.assets.ankle_mapping import ankle_constraint_terms, ankle_geometry, ankle_jacobian
from parallel_training.tasks.amp.mdp.parallel_interface import MOTOR_JOINT_NAMES, VIRTUAL_JOINT_NAMES


def _policy_obs(obs):
    if isinstance(obs, dict):
        return obs["policy"]
    return obs["policy"]


def main() -> None:
    env_cfg = VelocityEnvCfg()
    env_cfg.seed = 42
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        obs, _ = env.reset()
        policy_obs = _policy_obs(obs)
        action_dim = env.action_space.shape[-1]
        actor = build_test_actor(policy_obs.shape[-1], action_dim).to(policy_obs.device)
        print(f"policy_obs_shape={tuple(policy_obs.shape)} action_shape={(args_cli.num_envs, action_dim)}")

        with torch.inference_mode():
            for step in range(args_cli.steps):
                actions = actor(policy_obs.float())
                if actions.shape != (args_cli.num_envs, action_dim):
                    raise RuntimeError(f"unexpected action shape: {tuple(actions.shape)}")
                if not torch.isfinite(actions).all():
                    raise RuntimeError("policy produced non-finite actions")
                obs, reward, terminated, truncated, _ = env.step(actions)
                policy_obs = _policy_obs(obs)
                if not torch.isfinite(policy_obs).all() or not torch.isfinite(reward).all():
                    raise RuntimeError("Non-finite observation or reward")
                if args_cli.check_ankle:
                    robot = env.unwrapped.scene["robot"]
                    mid = robot.find_joints(list(MOTOR_JOINT_NAMES), preserve_order=True, as_proxy=True)[0].torch
                    vid = robot.find_joints(list(VIRTUAL_JOINT_NAMES), preserve_order=True, as_proxy=True)[0].torch
                    for leg, start, side in ((0, 4, "left"), (1, 10, "right")):
                        m = robot.data.joint_pos.torch[:, mid[2 * leg : 2 * leg + 2]]
                        v = robot.data.joint_pos.torch[:, vid[start : start + 2]]
                        f, _, fv = ankle_constraint_terms(m, v, side)
                        length = ankle_geometry(side, str(m.device), m.dtype)["rod_length_m"]
                        length_error = ((length.square() + 2 * f).sqrt() - length).abs().max()
                        j = ankle_jacobian(m, v, side=side)
                        if not torch.isfinite(j).all():
                            raise RuntimeError("Non-finite geometric Jacobian")
                        print(
                            f"{side}: rod_length_error_m={length_error.item():.3e} "
                            f"constraint_condition={torch.linalg.cond(fv).max().item():.3f}"
                        )
                print(
                    f"step={step} reward_finite={bool(torch.isfinite(reward).all())} "
                    f"terminated={int(terminated.sum())} truncated={int(truncated.sum())}"
                )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
