"""Train the parallel velocity task with Isaac Lab EA startup ordering."""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--max_iterations", type=int, default=2)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output_dir", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import parallel_training.tasks  # noqa: E402,F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from parallel_training.tasks.amp.config.parallel.agents.velocity_ppo_cfg import (  # noqa: E402
    VelocityPPORunnerCfg,
)
from parallel_training.tasks.amp.config.parallel.env_cfg import VelocityEnvCfg  # noqa: E402


def main() -> None:
    output_dir = args_cli.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = VelocityEnvCfg()
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.log_dir = str(output_dir)

    agent_cfg = VelocityPPORunnerCfg()
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.device
    agent_cfg.experiment_name = "parallel_velocity_sim2sim_probe"

    env = gym.make("ParallelTraining-Velocity-Parallel", cfg=env_cfg)
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cfg = agent_cfg.to_dict()
    # Isaac Lab EA emits distribution-era fields that are not accepted by the
    # locally installed rsl_rl MLPModel API.  This task uses deterministic
    # actor/critic MLPs, so remove only those compatibility-only fields.
    for model_cfg in (runner_cfg["actor"], runner_cfg["critic"]):
        for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
            model_cfg.pop(key, None)
    runner_cfg["actor"]["distribution_cfg"] = {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
    }
    runner = OnPolicyRunner(wrapped_env, runner_cfg, log_dir=str(output_dir), device=args_cli.device)
    export_dir = output_dir / "exported"
    print("runner_initialized", flush=True)
    try:
        print("learn_start", flush=True)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        print("learn_returned", flush=True)
        runner.export_policy_to_jit(path=str(export_dir), filename="policy.pt")
        print(f"checkpoint_dir={output_dir}")
        print(f"torchscript_policy={export_dir / 'policy.pt'}")
    except BaseException as exc:
        print(f"learn_exception={type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise
    finally:
        wrapped_env.close()
        simulation_app.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
